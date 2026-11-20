In this assignment, you get to experiment with large-scale
context-free grammar (CFG) parsing using Python and NLTK. More
specifically, we are asking you to implement the Cocke-Kasami-Younger
(CKY) algorithm for bottom-up CFG parsing, and apply it to the word
and the parsing problem of English.

The ingredients are: the grammar, the test sentences, and the
parser. We provide the first two ingredients. Please implement the
parser from scratch, using NLTK only to represent
[grammars](https://www.nltk.org/api/nltk.grammar.html) and
[trees](https://www.nltk.org/api/nltk.tree.html).

### Grammar and corpus loading (10 points)

The grammar stems from a project dealing with implementing spoken
language processing systems in the airline industry -- the [Airline
Travel Information System](https://catalog.ldc.upenn.edu/docs/LDC93S4B/corpus.html) (ATIS). The ATIS CFG is available in the
NLTK [data](https://www.nltk.org/howto/data.html) package, together with 98 test sentences. You can
initialize the resources this way:

```python
grammar = nltk.data.load("grammars/large_grammars/atis.cfg")     # load the grammar
s = nltk.data.load("grammars/large_grammars/atis_sentences.txt") # load raw sentences
t = nltk.parse.util.extract_test_sentences(s)                    # extract test sentences
```

At this point, `t` is a list of tuples of length two, one per sentence. The
first element of each tuple is the tokenized sentence, and the second
element is the number of parses for that sentence according to the
`grammar`. Note that this number can be zero.

NLTK already implements a number of parsing algorithms (see the
documentation of [nltk.parse](https://www.nltk.org/howto/parse.html) for the list). You can try one to
see if you loaded the grammar correctly:

```python
# initialize the parser
parser = nltk.parse.BottomUpChartParser(grammar)

# parse all test sentences
for sentence in t:
    parser.chart_parse(sentence[0])
```

However, the NLTK version of the ATIS grammar is not in [Chomsky Normal
Form](https://en.wikipedia.org/wiki/Chomsky_normal_form) (CNF), which you will need for your CKY parser. 
Pick one of these three methods for obtaining a grammar in CNF:

- [Download the CNF grammar we provide on Github](https://github.com/coli-saar/cl/blob/main/a3/atis.zip). You can then read the grammar from the file using [CFG.fromstring()](https://www.nltk.org/howto/grammar.html#grammar-parsing)  and utilize the  features of the [nltk.grammar](https://www.nltk.org/howto/grammar.html) module on the resulting object.

- Apply the [chomsky_normal_form](https://tedboy.github.io/nlps/generated/generated/nltk.Tree.chomsky_normal_form.html) function from NLTK to the NLTK ATIS grammar.

- Implement your own conversion function for extra credit.

### Recognizer (45 points)

Implement the CKY algorithm and use it as a
recognizer. That is, given an input sentence, your program should
decide whether the sentence is in the language of the CFG or not. Test
the recognizer on the ATIS test sentences (not all of which are grammatical), but also by feeding it
other sentences to see whether it properly rejects ungrammatical
sentences as well. Submit some of the ungrammatical sentences you
tried.

### Parser (35 points)

Now extend your CKY recognizer into a parser by
adding backpointers. Also implement a function that extracts the set
of all parse trees from the backpointers in the chart. Feel free to
use the NLTK module [nltk.tree](https://www.nltk.org/howto/tree.html) for this purpose.

Notice that if you choose to represent the set of trees as a Python set,
you have to use objects of class `ImmutableTree`; raw `Tree` objects cannot
be elements of a Python set. Alternatively, you can use Python lists
instead of sets if you can provide a good argument why this does not affect
asymptotic complexity.

### Presenting your results (10 points)

Submit your code, outputs, and a `README` file. The
outputs should consist of at least: (1) your parsing results (number
of parses per sentence), as a text file with one line of the form
`sentence\t#parses` for each test sentence, where `\t` is a
tab character; (2) pictures of the parse trees for an ATIS test
sentence with two to five parses. You can visualize an NLTK tree using
its `draw` method, and check your parse tree counts against 
[the counts in NLTK](https://www.nltk.org/howto/parse.html#unit-tests-for-large-context-free-grammars).

### Extra credit

If you still have time left, here's an idea for an extra credits project.
Perhaps it has occurred to you that it is quite
wasteful to compute all parse trees just to find out how many parse
trees there are. Figure out how to compute the number of parse trees
for an entry $A \in \mbox{Ch}(i,k)$ from your chart with backpointers,
without actually computing these parse trees. Verify that you get the
correct results, and compare the efficiency of your new procedure to
your earlier solution.

