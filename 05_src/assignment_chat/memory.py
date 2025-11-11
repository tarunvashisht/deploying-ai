"""
Memory Management Module
Handles conversation history and context management.
"""

from typing import List, Dict

class ConversationMemory:
    """
    Manages conversation history with optional sliding window for long conversations.
    """
    
    def __init__(self, max_messages: int = 20):
        """
        Initialize conversation memory.
        
        Args:
            max_messages: Maximum number of messages to retain (default: 20)
        """
        self.messages: List[Dict[str, str]] = []
        self.max_messages = max_messages
    
    def add_message(self, role: str, content: str):
        """
        Add a message to conversation history.
        
        Args:
            role: Either 'user' or 'assistant'
            content: The message content
        """
        self.messages.append({"role": role, "content": content})
        
        # Implement sliding window if exceeding max_messages
        if len(self.messages) > self.max_messages:
            # Keep system message if present, then apply sliding window
            system_messages = [msg for msg in self.messages if msg["role"] == "system"]
            conversation_messages = [msg for msg in self.messages if msg["role"] != "system"]
            
            # Keep the most recent messages
            self.messages = system_messages + conversation_messages[-(self.max_messages - len(system_messages)):]
    
    def get_messages(self) -> List[Dict[str, str]]:
        """
        Get all messages in the conversation history.
        
        Returns:
            List of message dictionaries
        """
        return self.messages.copy()
    
    def clear(self):
        """
        Clear all conversation history.
        """
        self.messages = []
    
    def get_context_summary(self) -> str:
        """
        Generate a summary of the conversation context.
        
        Returns:
            Summary string
        """
        if not self.messages:
            return "No conversation history."
        
        user_messages = [msg for msg in self.messages if msg["role"] == "user"]
        assistant_messages = [msg for msg in self.messages if msg["role"] == "assistant"]
        
        return f"Conversation: {len(user_messages)} user messages, {len(assistant_messages)} assistant responses"
    
    def get_message_count(self) -> int:
        """
        Get the total number of messages.
        
        Returns:
            Number of messages
        """
        return len(self.messages)
