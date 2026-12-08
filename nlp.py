import spacy

# Load the small English language model
nlp = spacy.load("en_core_web_sm")

# Named-entity types that make no sense as ConceptNet concepts
SKIP_LABELS = {"DATE", "TIME", "CARDINAL", "ORDINAL", "PERCENT", "MONEY", "QUANTITY"}

# Nouns too vague to carry any commonsense knowledge
GENERIC = {
    "people", "person", "thing", "something", "anything",
    "way", "reason", "kind", "lot", "one",
}


def extract_entities(text, max_entities=4):
    """
    Extract important nouns and named entities
    from the user's question.
    """
    doc = nlp(text)

    found = []

    # Noun phrases -> lemma of the head noun
    for chunk in doc.noun_chunks:
        root = chunk.root
        if root.pos_ in ("NOUN", "PROPN") and not root.is_stop:
            lemma = root.lemma_.lower().strip()
            if lemma and lemma not in GENERIC:
                found.append(lemma)

    # Named entities (places, people, organisations...)
    for entity in doc.ents:
        if entity.label_ in SKIP_LABELS:
            continue
        name = entity.text.lower().strip()
        if name.startswith("the "):
            name = name[4:]
        if name and name not in GENERIC:
            found.append(name)

    # Remove duplicates while preserving order
    return list(dict.fromkeys(found))[:max_entities]