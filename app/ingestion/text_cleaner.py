
import re


class TextCleaner:
    """
    Cleans Markdown document text while preserving
    headings, paragraphs, lists and meaningful content.
    """

    @staticmethod
    def clean(text: str) -> str:
        if not text:
            return ""

        # Normalize Windows and Mac line endings.
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        # Remove trailing spaces from each line.
        lines = [line.rstrip() for line in text.split("\n")]

        text = "\n".join(lines)

        # Replace tabs with spaces.
        text = text.replace("\t", "    ")

        # Limit excessive blank lines to two.
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Remove leading and trailing whitespace.
        return text.strip()
