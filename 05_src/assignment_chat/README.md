# AI Chat Assistant - Assignment 2

## Overview

This is an AI-powered chat assistant with a distinct personality and multiple specialized services. The assistant acts as a knowledgeable and helpful companion with conversational memory.

## Personality

The chat client has a friendly, professional, and slightly witty personality. It maintains context throughout conversations and provides helpful, natural responses.

## Services

### Service 1: Weather API Service
- **Backend**: OpenWeatherMap API (or similar public weather API)
- **Functionality**: Provides current weather information for any city
- **Transformation**: Converts structured API data into natural, conversational responses
- **Example**: "What's the weather in Toronto?" → Natural language weather description

### Service 2: Semantic Search Service
- **Backend**: ChromaDB with persistent storage
- **Dataset**: [Describe your dataset here - e.g., course materials, documentation, FAQs]
- **Functionality**: Answers questions by searching through embedded documents
- **Approach**: Semantic similarity search using embeddings
- **Example**: "What are the best practices for prompt engineering?" → Relevant information from knowledge base

### Service 3: Function Calling Service
- **Implementation**: OpenAI Function Calling
- **Functionality**: Performs calculations, data transformations, or other structured tasks
- **Example**: "Calculate the compound interest on $1000 at 5% for 3 years" → Structured calculation result

## Guardrails

The system implements the following restrictions:

1. **System Prompt Protection**: Prevents users from accessing or modifying the system prompt
2. **Restricted Topics**: Refuses to engage with questions about:
   - Cats or dogs
   - Horoscopes or Zodiac signs
   - Taylor Swift

## Memory Management

- Maintains conversation history throughout the session
- Tracks context for coherent multi-turn conversations
- (Optional) Implements sliding window for very long conversations

## Technical Implementation

### Architecture
```
assignment_chat/
├── app.py                 # Main Gradio application
├── services/
│   ├── weather_service.py    # API service
│   ├── semantic_service.py   # Semantic search
│   └── function_service.py   # Function calling
├── guardrails.py          # Content filtering and restrictions
├── memory.py              # Conversation memory management
└── README.md              # This file
```

### Dependencies
All dependencies are from the standard course environment:
- openai
- gradio
- chromadb
- requests
- pandas

## Usage

To run the chat assistant:

```bash
python app.py
```

Then open your browser to the Gradio interface URL (typically http://127.0.0.1:7860)

## Implementation Decisions

1. **Weather API Choice**: [Explain why you chose this API]
2. **Dataset Selection**: [Explain your dataset choice]
3. **Function Calling Approach**: [Explain your implementation]
4. **Memory Strategy**: [Explain how you handle conversation history]
5. **Personality Design**: [Explain the personality choices]

## Testing

Test scenarios implemented:
- [ ] Weather queries work correctly
- [ ] Semantic search returns relevant results
- [ ] Function calling executes properly
- [ ] Guardrails block restricted topics
- [ ] System prompt cannot be accessed
- [ ] Conversation memory persists
- [ ] Natural language transformation is applied

## Known Limitations

- [List any known limitations or edge cases]

## Future Improvements

- [Suggest potential enhancements]
