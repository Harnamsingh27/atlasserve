from atlasserve.chunking import split_into_chunks


def test_split_into_chunks_with_overlap():
    text = " ".join(f"word{i}" for i in range(20))
    chunks = split_into_chunks(text, chunk_size_words=8, overlap_words=2)
    assert len(chunks) == 3
    assert chunks[0].metadata["start_word"] == 0
    assert chunks[1].metadata["start_word"] == 6
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]
