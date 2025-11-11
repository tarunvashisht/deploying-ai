"""
Function Calling Service
Implements structured function calling using OpenAI's function calling feature.
"""

import json
from typing import Dict, Any, Optional

class FunctionService:
    """
    Service for executing structured function calls.
    """
    
    def __init__(self):
        """
        Initialize the function service with available functions.
        """
        self.functions = {
            "calculate_compound_interest": self.calculate_compound_interest,
            "convert_currency": self.convert_currency,
            "calculate_percentage": self.calculate_percentage
        }
    
    @staticmethod
    def get_function_definitions() -> list:
        """
        Get OpenAI function definitions for function calling.
        
        Returns:
            List of function definition dictionaries
        """
        return [
            {
                "name": "calculate_compound_interest",
                "description": "Calculate compound interest for an investment",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "principal": {
                            "type": "number",
                            "description": "The initial principal amount"
                        },
                        "rate": {
                            "type": "number",
                            "description": "The annual interest rate as a percentage"
                        },
                        "years": {
                            "type": "number",
                            "description": "The number of years"
                        },
                        "compounds_per_year": {
                            "type": "integer",
                            "description": "Number of times interest is compounded per year (default: 1)",
                            "default": 1
                        }
                    },
                    "required": ["principal", "rate", "years"]
                }
            },
            {
                "name": "convert_currency",
                "description": "Convert an amount from one currency to another (simplified conversion)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {
                            "type": "number",
                            "description": "The amount to convert"
                        },
                        "from_currency": {
                            "type": "string",
                            "description": "The source currency code (USD, EUR, GBP, CAD)"
                        },
                        "to_currency": {
                            "type": "string",
                            "description": "The target currency code (USD, EUR, GBP, CAD)"
                        }
                    },
                    "required": ["amount", "from_currency", "to_currency"]
                }
            },
            {
                "name": "calculate_percentage",
                "description": "Calculate percentage, percentage increase/decrease, or find what percentage one number is of another",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "value": {
                            "type": "number",
                            "description": "The value to calculate percentage from"
                        },
                        "total": {
                            "type": "number",
                            "description": "The total value or original value"
                        },
                        "operation": {
                            "type": "string",
                            "enum": ["percentage_of", "increase", "decrease"],
                            "description": "The type of percentage calculation"
                        }
                    },
                    "required": ["value", "total", "operation"]
                }
            }
        ]
    
    def execute_function(self, function_name: str, arguments: Dict[str, Any]) -> str:
        """
        Execute a function by name with given arguments.
        
        Args:
            function_name: Name of the function to execute
            arguments: Dictionary of function arguments
            
        Returns:
            Function result as a string
        """
        if function_name not in self.functions:
            return f"Unknown function: {function_name}"
        
        try:
            result = self.functions[function_name](**arguments)
            return result
        except Exception as e:
            return f"Error executing {function_name}: {str(e)}"
    
    @staticmethod
    def calculate_compound_interest(principal: float, rate: float, years: float, compounds_per_year: int = 1) -> str:
        """
        Calculate compound interest.
        
        Args:
            principal: Initial investment amount
            rate: Annual interest rate (as percentage)
            years: Number of years
            compounds_per_year: Compounding frequency per year
            
        Returns:
            Formatted result string
        """
        rate_decimal = rate / 100
        amount = principal * (1 + rate_decimal / compounds_per_year) ** (compounds_per_year * years)
        interest = amount - principal
        
        return (f"With an initial investment of ${principal:,.2f} at {rate}% annual interest "
                f"compounded {compounds_per_year} time(s) per year, after {years} years:\n"
                f"• Final amount: ${amount:,.2f}\n"
                f"• Total interest earned: ${interest:,.2f}")
    
    @staticmethod
    def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
        """
        Convert currency (simplified with fixed rates).
        
        Args:
            amount: Amount to convert
            from_currency: Source currency code
            to_currency: Target currency code
            
        Returns:
            Formatted conversion result
        """
        # Simplified exchange rates (relative to USD)
        rates = {
            "USD": 1.0,
            "EUR": 0.85,
            "GBP": 0.73,
            "CAD": 1.25
        }
        
        from_currency = from_currency.upper()
        to_currency = to_currency.upper()
        
        if from_currency not in rates or to_currency not in rates:
            return "Unsupported currency. Supported currencies: USD, EUR, GBP, CAD"
        
        # Convert to USD first, then to target currency
        usd_amount = amount / rates[from_currency]
        converted_amount = usd_amount * rates[to_currency]
        
        return (f"{amount:,.2f} {from_currency} = {converted_amount:,.2f} {to_currency}\n"
                f"(Note: Using simplified exchange rates for demonstration)")
    
    @staticmethod
    def calculate_percentage(value: float, total: float, operation: str) -> str:
        """
        Calculate percentages.
        
        Args:
            value: The value to calculate from
            total: The total or original value
            operation: Type of calculation (percentage_of, increase, decrease)
            
        Returns:
            Formatted calculation result
        """
        if operation == "percentage_of":
            percentage = (value / total) * 100
            return f"{value} is {percentage:.2f}% of {total}"
        
        elif operation == "increase":
            percentage_increase = ((value - total) / total) * 100
            return f"Increasing from {total} to {value} is a {percentage_increase:.2f}% increase"
        
        elif operation == "decrease":
            percentage_decrease = ((total - value) / total) * 100
            return f"Decreasing from {total} to {value} is a {percentage_decrease:.2f}% decrease"
        
        return "Unknown operation"
