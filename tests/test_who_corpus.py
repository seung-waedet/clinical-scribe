from scripts.build_who_corpus import repair_ligatures

VOCAB = {"definition", "first", "confirm", "specific", "the", "is"}


def test_ligatures_restored_only_when_result_is_a_word():
    assert repair_ligatures("Denition: rst conrm the", VOCAB) == "Definition: first confirm the"
    assert repair_ligatures("xyz is", VOCAB) == "xyz is"
