from collections import deque

from jsonschema import Draft202012Validator

schema = {
    "type": "object",
    "properties": {
        "disagregasi": {"enum": ["Nasional", "Provinsi", "Kabupaten/Kota"]},
        "tahun": {"type": "array", "items": {"type": "integer"}},
        "kolom": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"nama_kolom": {"type": "string"}},
                "required": ["nama_kolom"],
            },
        },
    },
    "required": ["disagregasi", "tahun", "kolom"],
}

obj = {"tahun": ["2023", 2024], "kolom": [{"nama_kolom": "periode"}, {"nama_kolom": 5}]}

validator = Draft202012Validator(schema)

print("=== 1. iter_errors given one error object per problem")
for e in validator.iter_errors(obj):
    print(e.path)

print("=== deque")
mydeck = deque()
mydeck.append(10)
mydeck.append("something")
print(mydeck)
mydeck.appendleft("unnes")
mydeck.appendleft("92")
print(mydeck)
print(list(mydeck))

print("=== map")
iterable = [1, 2, 3]
print(repr(iterable))
mapped = map(str, iterable)
print(repr(list(mapped)))
