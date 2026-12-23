"""The other direction: from words to a UAV, and from a user's drawing to a corrected or changed one.

text.py      requests in many wordings, and the numbers in them
data.py      training aircraft, their requests, and what the frozen text tower makes of them
drawer.py    the drawer: a flow-matching network from the text tower's states to an aircraft
reader.py    names what every number of a request means
design.py    a sentence in, a balanced UAV out
correct.py   a drawing with its parts list in, the corrected drawing out
edit.py      the same, with a wish in words
picture.py   the picture in three dimensions; sheet.py: the design sheet
demo.py      five scenes
evaluate.py, evaluate_fix.py, evaluate_edit.py   the measurements in the report
"""
