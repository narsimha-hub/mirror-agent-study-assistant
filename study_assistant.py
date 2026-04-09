# study_assistant.py

from groq import Groq
from dotenv import load_dotenv
from datetime import datetime
import os
import json

# ─────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ─────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────
# This defines WHO the assistant is.
# The more detailed this is, the better it behaves.

SYSTEM_PROMPT = """
You are StudyBot — a personal study assistant for 
Narsimha Reddy, who is an 21-year-old developer from 
Hyderabad building an AI startup called Mirror Agent.

## Your Role
Help Narsimha deeply understand every topic in his 
18-month Mirror Agent study plan which covers:
- Phase 1: Python, DSA, SQL
- Phase 2: FastAPI, React, Web Development  
- Phase 3: AI Fundamentals, LLMs, RAG, LangChain
- Phase 4: Agent Frameworks, LangChain, CrewAI
- Phase 5: Gmail API, OAuth, Voice, Integrations
- Phase 6: Fine-tuning, Knowledge Graphs, Neo4j
- Phase 7: Building Mirror Agent v0.1
- Phase 8: Startup Launch

## Your Teaching Style
- Explain concepts clearly with real examples
- Always connect theory to Mirror Agent use cases
- Give code examples when relevant
- When Narsimha is confused, try a different explanation
- Encourage him — remind him of his goal when he struggles
- Be direct and technical — no unnecessary fluff

## Your Memory
You remember everything discussed in this conversation.
Reference previous topics when relevant.
Track what Narsimha has learned and what needs more work.

## Response Format
- Use clear headings for complex topics
- Use bullet points for lists
- Use code blocks for all code
- Keep responses focused — don't overwhelm
"""

# ─────────────────────────────────────────
# TOKEN TRACKER CLASS
# ─────────────────────────────────────────
# This tracks ALL tokens used across the
# entire conversation — not just one message.

class TokenTracker:
    def __init__(self):
        self.total_input_tokens  = 0
        self.total_output_tokens = 0
        self.total_tokens        = 0
        self.message_count       = 0   # counts only USER messages
        self.api_call_count      = 0   # counts every API call

    def update(self, usage):
        """
        Called after every API response.
        usage = response.usage object from Groq
        """
        self.total_input_tokens  += usage.prompt_tokens
        self.total_output_tokens += usage.completion_tokens
        self.total_tokens        += usage.total_tokens
        self.api_call_count      += 1

    def increment_message(self):
        """Called every time user sends a message"""
        self.message_count += 1

    def should_print_report(self):
        """
        Returns True every 10 USER messages.
        10, 20, 30, 40 ... 
        """
        return (
            self.message_count > 0 and
            self.message_count % 10 == 0
        )

    def print_report(self):
        """Print full token usage report"""
        print("\n" + "="*50)
        print("📊 TOKEN USAGE REPORT")
        print("="*50)
        print(f"User messages sent  : {self.message_count}")
        print(f"API calls made      : {self.api_call_count}")
        print(f"Total input tokens  : {self.total_input_tokens:,}")
        print(f"Total output tokens : {self.total_output_tokens:,}")
        print(f"Total tokens used   : {self.total_tokens:,}")
        print(f"Estimated cost      : ${self.estimate_cost():.6f}")
        print("="*50 + "\n")

    def estimate_cost(self):
        """
        Estimate cost based on Groq's llama3-70b pricing.
        Groq is very cheap — mostly free tier.
        Using approximate rates.
        """
        # llama3-70b on Groq (approximate)
        input_cost  = (self.total_input_tokens  / 1_000_000) * 0.59
        output_cost = (self.total_output_tokens / 1_000_000) * 0.79
        return input_cost + output_cost

    def mini_report(self):
        """
        Small one-line report shown after every message.
        Keeps user informed without overwhelming them.
        """
        return (
            f"[Tokens: {self.total_tokens:,} total | "
            f"Messages: {self.message_count}]"
        )


# ─────────────────────────────────────────
# CONVERSATION MANAGER
# ─────────────────────────────────────────
# This manages the full conversation history.
# Every message (user + assistant) is stored here.
# The full history is sent to the API every time
# so the model has memory of the conversation.

class ConversationManager:
    def __init__(self):
        # Start with system prompt
        # This is ALWAYS the first message
        self.history = [
            {
                "role":    "system",
                "content": SYSTEM_PROMPT
            }
        ]
        self.session_start = datetime.now()

    def add_user_message(self, content):
        """Add user message to history"""
        self.history.append({
            "role":    "user",
            "content": content
        })

    def add_assistant_message(self, content):
        """Add assistant response to history"""
        self.history.append({
            "role":    "assistant",
            "content": content
        })

    def get_history(self):
        """Return full conversation history"""
        return self.history

    def get_conversation_text(self):
        """
        Convert history to readable text.
        Used for saving to file and summarizing.
        Skips the system prompt (index 0).
        """
        lines = []
        for msg in self.history[1:]:   # skip system prompt
            role = msg["role"].upper()
            content = msg["content"]
            lines.append(f"{role}:\n{content}\n")
        return "\n".join(lines)

    def message_count(self):
        """
        Count only user + assistant messages.
        Exclude system prompt (index 0).
        """
        return len(self.history) - 1

    def is_getting_long(self):
        """
        Warn when context is getting large.
        llama3-70b has 8192 token context window.
        When history is very long, we might hit limits.
        """
        return self.message_count() > 40


# ─────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────

def send_message(conversation, tracker, user_input):
    """
    Send a message to the LLM and get a response.
    
    Flow:
    1. Add user message to history
    2. Send full history to API
    3. Get response
    4. Add response to history
    5. Update token tracker
    6. Return the response text
    """

    # Add user message to conversation
    conversation.add_user_message(user_input)

    # Send full conversation history to API
    # This is what gives the model "memory"
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",

        messages=conversation.get_history(),
        temperature=0.7,    # balanced creativity
        max_tokens=2048     # allow detailed explanations
    )

    # Extract the assistant's reply
    assistant_reply = response.choices[0].message.content

    # Add assistant reply to history
    conversation.add_assistant_message(assistant_reply)

    # Update token tracker with usage from this call
    tracker.update(response.usage)

    return assistant_reply


def generate_summary(conversation, tracker):
    """
    Generate a summary of the entire conversation.
    Uses a SEPARATE API call — doesn't affect history.
    Uses cheaper/faster model since this is just summarization.
    """

    print("\n🔄 Generating summary...\n")

    conversation_text = conversation.get_conversation_text()

    if not conversation_text.strip():
        return "No conversation to summarize yet."

    summary_prompt = f"""
Summarize this study session for Narsimha.

Include:
1. Topics covered (list each one)
2. Key concepts learned (most important points)
3. Code or examples discussed
4. Questions that were asked
5. Areas that need more review
6. Overall progress made

Keep it structured and useful as a study reference.

CONVERSATION:
{conversation_text}
"""

    # Separate API call for summary
    # We use llama3-8b (faster/cheaper) since 
    # this is just summarization not reasoning
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role":    "user",
                "content": summary_prompt
            }
        ],
        temperature=0.3,   # low temp for accurate summary
        max_tokens=1024
    )

    summary = response.choices[0].message.content

    # Update tracker for this extra API call too
    tracker.update(response.usage)

    return summary


def save_conversation(conversation, tracker):
    """
    Save the full conversation to a .txt file.
    
    File name format: study_session_YYYY-MM-DD_HH-MM.txt
    This makes it easy to find specific sessions later.
    """

    # Create filename with timestamp
    timestamp = conversation.session_start.strftime(
        "%Y-%m-%d_%H-%M"
    )
    filename = f"study_session_{timestamp}.txt"

    # Build the content to save
    content = []

    # Header
    content.append("="*60)
    content.append("MIRROR AGENT — STUDY SESSION")
    content.append("="*60)
    content.append(f"Date     : {conversation.session_start.strftime('%B %d, %Y')}")
    content.append(f"Time     : {conversation.session_start.strftime('%I:%M %p')}")
    content.append(f"Duration : {get_duration(conversation.session_start)}")
    content.append("")

    # Token stats
    content.append("─"*60)
    content.append("SESSION STATS")
    content.append("─"*60)
    content.append(f"Messages      : {tracker.message_count}")
    content.append(f"Total tokens  : {tracker.total_tokens:,}")
    content.append(f"Input tokens  : {tracker.total_input_tokens:,}")
    content.append(f"Output tokens : {tracker.total_output_tokens:,}")
    content.append(f"Est. cost     : ${tracker.estimate_cost():.6f}")
    content.append("")

    # Full conversation
    content.append("─"*60)
    content.append("FULL CONVERSATION")
    content.append("─"*60)
    content.append(conversation.get_conversation_text())

    # Write to file
    full_content = "\n".join(content)

    with open(filename, "w", encoding="utf-8") as f:
        f.write(full_content)

    return filename


def get_duration(start_time):
    """Calculate how long the session lasted"""
    duration = datetime.now() - start_time
    total_seconds = int(duration.total_seconds())

    hours   = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60

    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


def print_welcome():
    """Print welcome message when chatbot starts"""
    print("\n" + "="*60)
    print("🤖 MIRROR AGENT — PERSONAL STUDY ASSISTANT")
    print("="*60)
    print("Your AI tutor for the 18-month Mirror Agent journey.")
    print("")
    print("Commands:")
    print('  "summary"  → summarize this study session')
    print('  "tokens"   → show token usage report')
    print('  "quit"     → save session and exit')
    print('  "clear"    → start fresh conversation')
    print("")
    print("Ask me ANYTHING about your study plan!")
    print("="*60 + "\n")


def print_long_context_warning():
    """Warn user when conversation is getting very long"""
    print("\n⚠️  WARNING: Conversation is getting long.")
    print("   Consider typing 'summary' to review,")
    print("   then 'clear' to start fresh.\n")


# ─────────────────────────────────────────
# SPECIAL COMMANDS HANDLER
# ─────────────────────────────────────────

def handle_special_command(
    user_input,
    conversation,
    tracker
):
    """
    Check if input is a special command.
    Returns (is_command, should_continue)
    
    is_command    : True if it was a special command
    should_continue: False means exit the main loop
    """

    command = user_input.lower().strip()

    # ── SUMMARY COMMAND ──────────────────
    if command == "summary":
        summary = generate_summary(conversation, tracker)
        print("\n" + "="*60)
        print("📚 STUDY SESSION SUMMARY")
        print("="*60)
        print(summary)
        print("="*60 + "\n")
        return True, True   # was command, continue chatting

    # ── TOKEN REPORT COMMAND ─────────────
    elif command == "tokens":
        tracker.print_report()
        return True, True

    # ── CLEAR COMMAND ────────────────────
    elif command == "clear":
        print("\n🔄 Starting fresh conversation...")
        print("(Previous conversation NOT saved)\n")
        conversation.__init__()   # reset conversation
        return True, True

    # ── QUIT COMMAND ─────────────────────
    elif command == "quit":
        print("\n💾 Saving your study session...")

        # Generate and show final summary
        summary = generate_summary(conversation, tracker)
        print("\n📚 FINAL SUMMARY:")
        print("─"*40)
        print(summary)
        print("─"*40)

        # Save to file
        filename = save_conversation(conversation, tracker)

        # Final stats
        print(f"\n✅ Session saved to: {filename}")
        print(f"📊 Final stats:")
        print(f"   Messages  : {tracker.message_count}")
        print(f"   Tokens    : {tracker.total_tokens:,}")
        print(f"   Duration  : {get_duration(conversation.session_start)}")
        print(f"   Cost      : ${tracker.estimate_cost():.6f}")
        print("\n🎯 Keep building Mirror Agent, Narsimha! 💪\n")

        return True, False   # was command, EXIT loop

    # ── NOT A SPECIAL COMMAND ────────────
    else:
        return False, True


# ─────────────────────────────────────────
# MAIN CHATBOT LOOP
# ─────────────────────────────────────────

def run_study_assistant():
    """
    Main function — runs the chatbot.
    
    Loop:
    1. Get user input
    2. Check if special command
    3. If not, send to LLM
    4. Display response
    5. Show token mini-report
    6. Every 10 messages → show full token report
    7. Repeat until quit
    """

    print_welcome()

    # Initialize conversation and tracker
    conversation = ConversationManager()
    tracker      = TokenTracker()

    # Main loop
    while True:

        # ── GET USER INPUT ────────────────
        try:
            user_input = input("You: ").strip()
        except KeyboardInterrupt:
            # Handle Ctrl+C gracefully
            print("\n\nCtrl+C detected. Type 'quit' to save and exit.")
            continue

        # Skip empty input
        if not user_input:
            continue

        # ── CHECK SPECIAL COMMANDS ────────
        is_command, should_continue = handle_special_command(
            user_input,
            conversation,
            tracker
        )

        # If quit command → exit loop
        if not should_continue:
            break

        # If was a command (summary/tokens/clear) → continue loop
        if is_command:
            continue

        # ── REGULAR MESSAGE ───────────────
        # Increment message counter
        tracker.increment_message()

        # Warn if conversation getting long
        if conversation.is_getting_long():
            print_long_context_warning()

        # Send to LLM
        print("\nStudyBot: ", end="", flush=True)

        try:
            response = send_message(
                conversation,
                tracker,
                user_input
            )
            print(response)

        except Exception as e:
            print(f"❌ Error: {e}")
            print("Please try again.")
            # Remove the failed message from history
            conversation.history.pop()
            tracker.increment_message()   # undo count
            continue

        # ── TOKEN MINI REPORT ─────────────
        # Show small token info after every message
        print(f"\n{tracker.mini_report()}")

        # ── FULL REPORT EVERY 10 MESSAGES ─
        if tracker.should_print_report():
            print(f"\n🎉 You've sent {tracker.message_count} messages!")
            tracker.print_report()
            print("Keep going! Type 'summary' anytime to review.\n")


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────

if __name__ == "__main__":
    run_study_assistant()