
This assignment assumes that you are using Python, and that you have
installed and familiarized yourself with the [NLTK 3 library](https://www.nltk.org/). For full
credit, do Problem 1 and one of Problem 2 and Problem 3. Feel free
to do all three, or to extend one of the problems, for extra credit.

Please do not use any NLTK classes except those that are explicitly allowed,
and no other Python library.
You can use [numpy](https://numpy.org/) in all assignments if you find it useful.


## 1 Zipf's Law

Investigate Zipf's Law empirically. Use the following freely available corpora:

- [King James Bible](https://raw.githubusercontent.com/coli-saar/cl/main/a1/kingjamesbible_tokenized.txt)
- [The Jungle Book](https://raw.githubusercontent.com/coli-saar/cl/main/a1/junglebook.txt)
- [SETIMES Bulgarian-Turkish parallel newspaper text](https://huggingface.co/datasets/community-datasets/setimes) (bg-tr)

For each corpus, compute a list of unique words sorted by descending
frequency. Treat SETIMES as two separate corpora, one in Turkish and one in Bulgarian.
You will need to read up on how to iterate over a [Huggingface Dataset](https://huggingface.co/docs/datasets/index);
this is an investment that will pay off very quickly.

Feel free to tokenize however you like, e.g. by splitting
at whitespace. Use the Python library [matplotlib](https://matplotlib.org/) to plot the
frequency curves for the corpora, i.e. x-axis is position in the
frequency list, y-axis is frequency. Make sure to provide both a plot
with linear axes and one with log-log axes (see methods
[matplotlib.pyplot.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.plot.html) and [matplotlib.pyplot.loglog](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.loglog.html)) for
each corpus.

Provide a brief discussion of the findings, as well as the source
code.



## 2 Random Text Generation

In this assignment, you will reimplement the "[Dissociated Press](https://en.wikipedia.org/wiki/Dissociated_press)"
system that was developed by MIT students in the 1970s. The purpose of this system is to generate random text from
an *n*-gram model over a corpus.

We have provided a [Python class for training n-gram models](https://github.com/coli-saar/cl/blob/main/a1/ngram.py) that you're welcome to use. Train an instance of this class on a
corpus of your choice (from the problem above or elsewhere), and name it `ngram`. You can then use `ngram[context]` to determine the
probability distribution for the next word given the previous *n*-1
words. Given this distribution, you can use the `generate` method 
from the NLTK class [ProbDistI](https://www.nltk.org/api/nltk.probability.html#nltk.probability.ProbDistI) to generate the next random
word.

Use your system to produce a number of text samples of 100 words each. 
Vary *n* from 2 to 4. Submit a few interesting texts
that your system generates for each *n*, and discuss how the quality (and
creativity) of the generated outputs changes with *n*. Also submit
your source code, and document any dependencies, such as links to the
selected corpora.


## 3 Statistical Dependence

In statistical NLP we frequently make independence assumptions about
relevant events which are not actually correct in reality. We are
asking you to test the independence assumptions of unigram language
models.

*Pointwise mutual information*,

```math
\mathrm{pmi}(w_1,w_2) = \log \frac{P(X_t = w_1, X_{t+1} = w_2)}{P(X_t =
  w_1) \cdot P(X_{t+1} = w_2)}
\approx \log \frac{C(w_1 w_2) \cdot N}{C(w_1) \cdot C(w_2)},
```

is a measure of statistical dependence of the events $X_t = w_1$ and
$X_{t+1} = w_2$; $C(w)$ is the absolute frequency and $N$ is the size
of the corpus. If the probability of the next word in the corpus being
$w_2$ is unaffected by the probability of the previous word being
$w_1$, then $\mathrm{pmi}(w_1,w_2) = 0$; otherwise the pmi is positive
or negative.

Calculate the pmi for all successive pairs $(w_1, w_2)$ of words in a
corpus of your choice. Words (not word pairs!) that occur in the
corpus less than 10 times should be ignored. List the 20 word pairs
with the highest pmi value and the 20 word pairs with the lowest pmi
value.

Document and submit your observations and code. Discuss the validity
of the independence assumption for unigram models.
