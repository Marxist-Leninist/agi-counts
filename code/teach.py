"""Round 16 teaching data.

This is DATA the system learns from at run time -- the learner in
generalise.py contains no relation names, no synonym lists and no
paraphrase templates.  Everything it knows about how a relation can be
worded comes from these worked examples.

Format
------
GROUP blocks: several `say:` lines state the SAME fact in different
words; the `means:` line gives the canonical (subject | relation |
object) triple for that fact, with single-token fillers and no
determiners.  Groups that share the same canonical relation phrase pool
their surface frames into one relation -- that pooling is what makes a
frame learned with one pair of fillers applicable to new fillers.
`ask:` lines are example questions about the group's fact; in each ask
line exactly one of the two fillers is mentioned, and the other is the
answer.

CHAIN blocks: a tiny passage (facts: lines), a question, and the
answer.  From these the learner derives which relation sequences may be
composed (e.g. in + in -> in) and which relations can answer a
"where" question.
"""

TEACHING = """
GROUP
means: train | passes | harbour
say: The train passes the harbour.
say: The train goes past the harbour.
say: The harbour is passed by the train.
ask: What does the train pass?
ask: What passes the harbour?
ask: What goes past the harbour?

GROUP
means: ferry | passes | pier
say: The ferry passes the pier.
say: The ferry sails past the pier.
say: The pier is passed by the ferry.
ask: What does the ferry pass?

GROUP
means: letter | is in | envelope
say: The letter is in the envelope.
say: The letter lies inside the envelope.
say: The envelope contains the letter.
ask: Where is the letter?
ask: What is in the envelope?
ask: What lies inside the envelope?

GROUP
means: key | is in | drawer
say: The key is in the drawer.
say: The key sits inside the drawer.
say: The drawer holds the key.
ask: Where is the key?

GROUP
means: apple | is in | box
say: Mia put the apple in the box.
say: Mia placed the apple inside the box.
say: The apple was put in the box by Mia.
ask: Where is the apple?

GROUP
means: owen | works at | bakery
say: Owen works at the bakery.
say: Owen is employed at the bakery.
say: The bakery employs Owen.
ask: Where does Owen work?
ask: Who works at the bakery?

GROUP
means: ruth | works at | library
say: Ruth works at the library.
say: Ruth has a job at the library.
ask: Where does Ruth work?

GROUP
means: carl | brother of | dan
say: Carl's brother is Dan.
say: Dan is Carl's brother.
say: Dan is the brother of Carl.
ask: Who is Carl's brother?

GROUP
means: eve | sister of | fay
say: Eve's sister is Fay.
say: Fay is Eve's sister.
say: Fay is the sister of Eve.
ask: Who is Eve's sister?

GROUP
means: attic | is above | kitchen
say: The attic is above the kitchen.
say: The kitchen is below the attic.
ask: What is above the kitchen?

GROUP
means: depot | is next to | school
say: The depot is next to the school.
say: The depot stands beside the school.
ask: What is next to the school?
ask: What stands beside the school?

GROUP
means: box | is at | shed
say: Ben moved the box to the shed.
say: Ben took the box to the shed.
say: The box was moved to the shed by Ben.

CHAIN
facts: The letter is in the envelope.
facts: Ana put the envelope in the drawer.
ask: Where is the letter?
answer: drawer

CHAIN
facts: The apple is in the box.
facts: Ben moved the box to the shed.
ask: Where is the apple?
answer: shed

CHAIN
facts: Carl's brother is Dan.
facts: Dan works at the bakery.
ask: Where does Carl's brother work?
answer: bakery

CHAIN
facts: The key is in the drawer.
facts: The drawer is in the van.
ask: Where is the key?
answer: van

CHAIN
facts: The letter is in the envelope.
facts: Ana put the envelope in the drawer.
facts: The drawer is in the van.
ask: Where is the letter?
answer: van
"""
