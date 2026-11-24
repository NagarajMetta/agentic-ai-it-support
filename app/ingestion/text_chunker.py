
import re


class TextChunker:
    """
    Splits document text into smaller chunks.

    Tries to preserve paragraph boundaries and
    applies configurable overlap between chunks.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150
    ):

        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> list[str]:

        if not text or not text.strip():
            return []

        # Split content using paragraph boundaries.
        paragraphs = re.split(r"\n\s*\n", text.strip())

        chunks = []
        current_chunk = ""

        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if not paragraph:
                continue

            # Handle paragraphs larger than chunk_size.
            if len(paragraph) > self.chunk_size:

                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""

                chunks.extend(
                    self._split_large_paragraph(paragraph)
                )

                continue

            # Check whether paragraph fits in current chunk.
            if len(current_chunk) + len(paragraph) + 2 <= self.chunk_size:

                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph

            else:

                # Save the current chunk.
                if current_chunk:
                    chunks.append(current_chunk)

                # Start next chunk with overlap.
                overlap_text = self._get_overlap(current_chunk)

                current_chunk = (
                    overlap_text + "\n\n" + paragraph
                    if overlap_text
                    else paragraph
                )

                # Ensure chunk doesn't exceed the configured size.
                if len(current_chunk) > self.chunk_size:
                    chunks.extend(
                        self._split_large_paragraph(current_chunk)
                    )
                    current_chunk = ""

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _get_overlap(self, text: str) -> str:

        if not text or self.chunk_overlap == 0:
            return ""

        return text[-self.chunk_overlap:].strip()

    def _split_large_paragraph(self, paragraph: str) -> list[str]:
        """
        Split a large paragraph by words while maintaining overlap.
        """

        words = paragraph.split()

        chunks = []
        current_words = []

        for word in words:

            candidate = " ".join(current_words + [word])

            if len(candidate) <= self.chunk_size:
                current_words.append(word)

            else:

                if current_words:
                    previous_chunk = " ".join(current_words)
                    chunks.append(previous_chunk)

                    overlap_text = self._get_overlap(previous_chunk)
                    current_words = overlap_text.split()

                current_words.append(word)

        if current_words:
            chunks.append(" ".join(current_words))

        return chunks
