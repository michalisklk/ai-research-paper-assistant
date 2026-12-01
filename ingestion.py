from pathlib import Path
from hashlib import sha256
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def index_pdf(uploaded_file, database):

    content = uploaded_file.getvalue()
    file_hash = sha256(content).hexdigest()

    # Check previously indexed files
    existing = database.get(include=["metadatas"])

    sources = {
        metadata["source"]
        for metadata in existing["metadatas"]
        if metadata and "source" in metadata
        and not metadata.get("file_hash")
    }

    for source in sources:
        path = Path(source)

        if path.is_file():
            if sha256(path.read_bytes()).hexdigest() == file_hash:
                return 0

    # Save PDF
    folder = Path("documents/uploads") / file_hash
    folder.mkdir(parents=True, exist_ok=True)

    saved_files = list(folder.glob("*.pdf"))

    if saved_files:
        path = saved_files[0]
    else:
        path = folder / Path(uploaded_file.name).name
        path.write_bytes(content)

    # Load PDF
    loader = PyPDFLoader(str(path))
    documents = loader.load()

    # Chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    chunks = [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]

    if not chunks:
        raise ValueError("No readable text found in PDF.")

    # Generate unique IDs
    ids = []

    for i, chunk in enumerate(chunks):
        chunk.metadata["file_hash"] = file_hash
        ids.append(f"{file_hash}_{i}")

    existing_ids = set(database.get(
        ids=ids,
        include=[]
    )["ids"])

    new_chunks = []
    new_ids = []

    for chunk, chunk_id in zip(chunks, ids):

        if chunk_id not in existing_ids:
            new_chunks.append(chunk)
            new_ids.append(chunk_id)

    if new_chunks:
        database.add_documents(
            documents=new_chunks,
            ids=new_ids
        )

    return len(new_chunks)