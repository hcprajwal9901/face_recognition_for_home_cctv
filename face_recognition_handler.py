with open("encodings.pkl", "rb") as f:
    data = pickle.load(f)
    self.known_encodings = data["encodings"]
    self.known_names = data["names"]
