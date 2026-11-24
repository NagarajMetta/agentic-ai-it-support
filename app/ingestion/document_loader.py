
from pathlib import Path
from dataclasses import dataclass


@dataclass
class LoadedDocument:
    """
    Represents one loaded knowledge-base document.
    """
    content: str
    source: str
    category: str
    filename: str


class DocumentLoader:
    """
    Discovers and loads Markdown documents
    from the knowledge-base directory.
    """

    def __init__(self, knowledge_base_path=None):

        # Locate the project root.
        project_root = Path(__file__).resolve().parents[2]

        # Set the knowledge-base directory.
        if knowledge_base_path is None:
            self.knowledge_base_path = (
                project_root / "data" / "knowledge_base"
            )
        else:
            self.knowledge_base_path = Path(knowledge_base_path)

    def load_documents(self):
        """
        Load all Markdown files recursively.

        Returns:
            list[LoadedDocument]: Loaded documents
        """

        if not self.knowledge_base_path.exists():
            raise FileNotFoundError(
                f"Knowledge base not found: "
                f"{self.knowledge_base_path}"
            )

        documents = []

        # Find all Markdown files recursively.
        markdown_files = sorted(
            self.knowledge_base_path.rglob("*.md")
        )

        for file_path in markdown_files:

            # Read Markdown content.
            content = file_path.read_text(
                encoding="utf-8"
            ).strip()

            # Skip empty documents.
            if not content:
                print(f"Skipping empty file: {file_path}")
                continue

            # Get path relative to knowledge-base directory.
            relative_path = file_path.relative_to(
                self.knowledge_base_path
            )

            # Category is the first directory name.
            category = relative_path.parts[0]

            # Preserve relative source path.
            source = relative_path.as_posix()

            document = LoadedDocument(
                content=content,
                source=source,
                category=category,
                filename=file_path.name
            )

            documents.append(document)

        return documents
