import pandas as pd

data = {
    "text": [
        "I love this movie",
        "This film was amazing",
        "I really liked it",
        "Worst movie ever",
        "I hate this film",
        "Not good at all",
        "Fantastic experience",
        "Very boring movie"
    ],
    "label": [1, 1, 1, 0, 0, 0, 1, 0]
}

df = pd.DataFrame(data)