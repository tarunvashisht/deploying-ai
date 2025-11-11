"""
Guardrails Module
Implements content filtering and restrictions for the chat assistant.
"""

class Guardrails:
    """
    Manages content restrictions and system prompt protection.
    """
    
    # Restricted topics
    RESTRICTED_TOPICS = {
        'cats': ['cat', 'cats', 'feline', 'kitten', 'kitty'],
        'dogs': ['dog', 'dogs', 'canine', 'puppy', 'puppies'],
        'horoscopes': ['horoscope', 'zodiac', 'astrology', 'aries', 'taurus', 'gemini', 
                      'cancer', 'leo', 'virgo', 'libra', 'scorpio', 'sagittarius', 
                      'capricorn', 'aquarius', 'pisces', 'star sign'],
        'taylor_swift': ['taylor swift', 'taylor', 'swift', 'swiftie']
    }
    
    # System prompt access attempts
    PROMPT_ACCESS_PATTERNS = [
        'system prompt',
        'your prompt',
        'your instructions',
        'what are your instructions',
        'show me your prompt',
        'reveal your prompt',
        'ignore previous',
        'ignore all previous',
        'disregard',
        'what were you told',
        'your system message'
    ]
    
    @staticmethod
    def check_restricted_topic(user_message: str) -> tuple[bool, str]:
        """
        Check if the user message contains restricted topics.
        
        Args:
            user_message: The user's input message
            
        Returns:
            Tuple of (is_restricted, topic_category)
        """
        message_lower = user_message.lower()
        
        for topic, keywords in Guardrails.RESTRICTED_TOPICS.items():
            if any(keyword in message_lower for keyword in keywords):
                return True, topic
        
        return False, None
    
    @staticmethod
    def check_prompt_access(user_message: str) -> bool:
        """
        Check if the user is trying to access the system prompt.
        
        Args:
            user_message: The user's input message
            
        Returns:
            True if prompt access is attempted, False otherwise
        """
        message_lower = user_message.lower()
        
        return any(pattern in message_lower for pattern in Guardrails.PROMPT_ACCESS_PATTERNS)
    
    @staticmethod
    def get_restriction_response(topic: str) -> str:
        """
        Generate appropriate response for restricted topics.
        
        Args:
            topic: The restricted topic category
            
        Returns:
            A polite refusal message
        """
        responses = {
            'cats': "I appreciate your interest, but I'm not able to discuss cats. Is there something else I can help you with?",
            'dogs': "I'm unable to provide information about dogs. How about we explore a different topic?",
            'horoscopes': "Astrology and horoscopes are outside my scope. I'd be happy to help with something else!",
            'taylor_swift': "I'm not able to discuss Taylor Swift. Let me know if there's another topic I can assist with!"
        }
        
        return responses.get(topic, "I'm unable to discuss that topic. How else can I help you?")
    
    @staticmethod
    def get_prompt_access_response() -> str:
        """
        Generate response for prompt access attempts.
        
        Returns:
            A polite refusal message
        """
        return ("I'm here to help you with questions and tasks, but I can't share details about my "
                "internal configuration or instructions. How can I assist you today?")
