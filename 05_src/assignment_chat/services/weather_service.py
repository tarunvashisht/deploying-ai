"""
Weather API Service
Provides weather information using a public API.
"""

import requests
import os
from typing import Dict, Optional

class WeatherService:
    """
    Service for retrieving and transforming weather data from OpenWeatherMap API.
    """
    
    def __init__(self):
        """
        Initialize the weather service.
        Note: You'll need to set OPENWEATHER_API_KEY in your .secrets file
        """
        self.api_key = os.getenv("OPENWEATHER_API_KEY", "")
        self.base_url = "https://api.openweathermap.org/data/2.5/weather"
    
    def get_weather(self, city: str) -> Optional[str]:
        """
        Get weather information for a city and transform it into natural language.
        
        Args:
            city: Name of the city
            
        Returns:
            Natural language weather description or None if request fails
        """
        if not self.api_key:
            return "Weather service is not configured. Please add OPENWEATHER_API_KEY to .secrets file."
        
        try:
            params = {
                "q": city,
                "appid": self.api_key,
                "units": "metric"  # Use metric units
            }
            
            response = requests.get(self.base_url, params=params, timeout=5)
            response.raise_for_status()
            
            data = response.json()
            return self._transform_weather_data(data, city)
            
        except requests.exceptions.RequestException as e:
            return f"I couldn't retrieve weather information for {city}. Please check the city name and try again."
        except Exception as e:
            return f"An error occurred while fetching weather data: {str(e)}"
    
    def _transform_weather_data(self, data: Dict, city: str) -> str:
        """
        Transform structured API data into natural language.
        
        Args:
            data: Weather API response data
            city: City name
            
        Returns:
            Natural language description
        """
        try:
            temp = data["main"]["temp"]
            feels_like = data["main"]["feels_like"]
            humidity = data["main"]["humidity"]
            description = data["weather"][0]["description"]
            wind_speed = data["wind"]["speed"]
            
            response = f"The weather in {city} is currently {description}. "
            response += f"The temperature is {temp}°C, though it feels like {feels_like}°C. "
            response += f"Humidity is at {humidity}%, with winds blowing at {wind_speed} m/s."
            
            # Add contextual advice
            if temp < 0:
                response += " Bundle up, it's freezing!"
            elif temp < 10:
                response += " It's quite chilly, you'll want a jacket."
            elif temp > 30:
                response += " It's quite hot out there, stay hydrated!"
            
            return response
            
        except KeyError as e:
            return f"I received weather data for {city}, but couldn't parse it properly."
