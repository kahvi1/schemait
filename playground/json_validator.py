from jsonschema import Draft202012Validator

# A tiny card schema: 3 required fields, one of them a list of objects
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

# A wrong answer, as Gemma might give it: disagregasi missing,
# the first year is text, the second column's name is a number
obj = {
    "tahun": ["2023", 2024],
    "kolom": [{"nama_kolom": "periode"}, {"nama_kolom": 5}],
}

validator = Draft202012Validator(schema)

print("=== 1. iter_errors gives one error object per problem")
for e in validator.iter_errors(obj):
    print(type(e).__name__, "| path:", e.path, "| message:", e.message)

print("\n=== 2. e.path is a deque (a list-like object); turn it into a list to read it")
for e in validator.iter_errors(obj):
    # print(e)
    print(list(e.path))

print("\n=== 3. join only accepts strings, and the path contains the int 1")
path = ["kolom", 1, "nama_kolom"]
try:
    print("/".join(path))
except TypeError as err:
    print("TypeError:", err)

print("\n=== 4. map(str, path) applies str() to every item")
print(list(map(str, path)))
print("/".join(map(str, path)))

print("\n=== 5. an empty path joins to '', and '' or '(root)' gives '(root)'")
print(repr("/".join(map(str, []))))
print(repr("" or "(root)"))
print(repr("tahun/0" or "(root)"))

print("\n=== 6. the same thing as a plain for loop")
problems = []
for e in validator.iter_errors(obj):
    where = "/".join(map(str, e.path)) or "(root)"
    problems.append(f"{where}: {e.message}")
for p in problems:
    print(p)

print("\n=== 7. the list comprehension in llm.py gives exactly the same list")
problems_lc = [
    f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}"
    for e in validator.iter_errors(obj)
]
print(problems_lc == problems)

print("\n=== 8. a correct answer gives an empty list")
good = {
    "disagregasi": "Provinsi",
    "tahun": [2023, 2024],
    "kolom": [{"nama_kolom": "periode"}],
}
print([e.message for e in validator.iter_errors(good)])
