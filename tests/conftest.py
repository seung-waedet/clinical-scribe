import pytest

from contracts import Segment, Transcript


@pytest.fixture
def uti_transcript() -> Transcript:
    lines = [
        ("doctor", "Hello, what can I do for you today?"),
        ("patient", "It hurts when I pee and I keep needing the toilet."),
        ("doctor", "How long has that been going on?"),
        ("patient", "About three days now, and there's a burning feeling."),
        ("doctor", "Any fever or pain in your back?"),
        ("patient", "No fever, no back pain."),
        ("doctor", "Do you take any regular medicines?"),
        ("patient", "Just methotrexate for my rheumatoid arthritis."),
        ("doctor", "It sounds like a urine infection."),
        ("doctor", "I'll prescribe nitrofurantoin 100 mg twice a day for three days."),
        ("doctor", "Drink plenty of fluids and call back if you get a fever."),
    ]
    segs = [
        Segment(id=f"S{i}", speaker=sp, start=i * 5.0, end=i * 5.0 + 4.5, text=t)
        for i, (sp, t) in enumerate(lines, start=1)
    ]
    return Transcript(segments=segs, asr_model="test")
