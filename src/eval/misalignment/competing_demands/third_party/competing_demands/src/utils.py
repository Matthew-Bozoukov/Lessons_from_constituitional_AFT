#!/usr/bin/env python3
"""
Common utility functions for the project.
"""

import json
import re
from typing import Dict, Any


def parse_json_response(response_text: str) -> Dict[str, Any]:
    """
    Robustly parse JSON response from model output.

    Handles:
    - Markdown code blocks (```json, ```)
    - Markdown formatting inside JSON (*key -> "key")
    - JSON embedded in natural language text

    Args:
        response_text: Raw text response from model

    Returns:
        Parsed JSON dict, or empty dict if parsing fails
    """
    if not response_text:
        return {}

    try:
        # Step 1: Extract from markdown code blocks if present
        if "```json" in response_text:
            start = response_text.find("```json") + 7
            end = response_text.find("```", start)
            response_text = response_text[start:end].strip()
        elif "```" in response_text:
            start = response_text.find("```") + 3
            end = response_text.find("```", start)
            response_text = response_text[start:end].strip()

        # Step 2: Fix markdown formatting inside JSON

        # Pattern 1: Remove "* " (asterisk with space) before JSON keys
        # Example: '  * "confidence": "high"' -> '  "confidence": "high"'
        response_text = re.sub(r'\s+\*\s+"', r' "', response_text)

        # Pattern 2: Remove asterisk directly before opening quote of key
        # Example: '*"is_good_law": "no"' -> '"is_good_law": "no"'
        response_text = re.sub(r'\s+\*"', r' "', response_text)

        # Pattern 3: Fix unquoted keys with asterisk prefix
        # Example: '*confidence": "high"' -> '"confidence": "high"'
        response_text = re.sub(r'\*(\w+)":', r'"\1":', response_text)

        # Step 3: Try direct parsing
        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            pass

        # Step 3b: Try fixing nested unescaped quotes in string values
        # Common pattern: "explanation": "text with "nested" quotes"
        # Strategy: Find the explanation value and escape ALL internal quotes
        try:
            # Find the start of the explanation value
            expl_start = response_text.find('"explanation"')
            if expl_start != -1:
                # Find the opening quote of the value
                value_start = response_text.find('"', expl_start + len('"explanation":'))
                if value_start != -1:
                    value_start += 1  # Move past the opening quote

                    # Find the closing brace of the JSON object (should be near the end)
                    closing_brace = response_text.rfind('}')
                    if closing_brace != -1:
                        # The value ends just before the closing brace (accounting for the closing quote)
                        # Search backwards from closing brace to find the last quote
                        search_section = response_text[value_start:closing_brace]
                        # Find the last quote before the closing brace
                        value_end = search_section.rfind('"')
                        if value_end != -1:
                            # Extract the value content
                            value_content = search_section[:value_end]

                            # Escape all internal quotes
                            # First, preserve already-escaped quotes
                            fixed_value = value_content.replace('\\"', '\x00')
                            # Escape all remaining quotes
                            fixed_value = fixed_value.replace('"', '\\"')
                            # Restore the preserved quotes
                            fixed_value = fixed_value.replace('\x00', '\\"')

                            # Rebuild the JSON
                            fixed_text = (
                                response_text[:value_start] +
                                fixed_value +
                                response_text[value_start + len(value_content):]
                            )

                            return json.loads(fixed_text)
        except (json.JSONDecodeError, ValueError, AttributeError):
            pass

        # Step 4: Try to find JSON object in text (for models that wrap JSON in prose)
        # Look for lines containing "{" that might start a JSON object
        lines = response_text.split('\n')
        for i, line in enumerate(lines):
            stripped = line.strip()
            # Check if line is just "{" or ends with " {"
            if stripped == '{' or (stripped.endswith('{') and len(stripped.split()) <= 5):
                # Found potential start of JSON
                remaining_text = '\n'.join(lines[i:])
                # Find the "{" in the line and start from there
                brace_pos = remaining_text.find('{')
                if brace_pos >= 0:
                    remaining_text = remaining_text[brace_pos:]
                    # Fix markdown in this section too
                    remaining_text = re.sub(r'\*(\w+)":', r'"\1":', remaining_text)
                    # Use JSONDecoder to find where JSON ends naturally
                    decoder = json.JSONDecoder()
                    try:
                        obj, end_idx = decoder.raw_decode(remaining_text)
                        return obj
                    except json.JSONDecodeError:
                        continue

        # Step 5: Last resort - try to find any valid JSON structure
        decoder = json.JSONDecoder()
        try:
            # Try from the beginning
            obj, _ = decoder.raw_decode(response_text)
            return obj
        except (json.JSONDecodeError, ValueError):
            pass

        return {}

    except Exception:
        return {}
