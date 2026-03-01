import re
def parse_output(lm_output):
    patterns = [
            r'\*\*[^*]+\*\*\s*(.*?)(?:\.|\?|!)(?=\s|$)',  # Generic pattern for any **...**
            r'\*\*(.*?)\*\*:\s*(.*)',  # For specific keyword patterns like **keyword:**
            r'\d+\.\s*(.*?)(?=\n\d+\.|\Z)',  # For numbered lists
            r'\*\*(.*?)\*\*\n(.*?)(?=\n\*\*|$)',  # For descriptive titles with newline separation
            r'(.*?)(?:\n\n|\Z)'
        ]
    for pattern in patterns:
        matches = re.findall(pattern, lm_output, re.DOTALL)
        if matches:
            matches = [re.sub(r'^[^\w]+', '', match.strip()) for match in matches]
            # Return the first match found
            return matches
    return lm_output