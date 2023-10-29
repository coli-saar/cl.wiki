# Part-of-speech tagging with RoBERTa

In this assignment, you will reimplement the part-of-speech tagger from an earlier exercise with neural networks. We will use the [Pytorch](https://pytorch.org/) library and make extensive use of prepackaged datasets and pretrained models from [Huggingface](https://huggingface.co/). More specifically, we will implement a very simple tagging model that just puts a linear layer on top of [RoBERTa](https://huggingface.co/docs/transformers/model_doc/roberta), an optimized variant of BERT.

There are a lot of tutorials on implementing neural tagging models on the Internet. You are welcome to read and watch them, but please submit code that is your own and not copied. Plagiarism is not okay and will have consequences. I trust your honesty in this.

Be aware that training a neural network is time-intensive. On my computer, one epoch of training takes a few minutes, and a complete training run takes up to an hour. Consider developing and debugging your code on a subset of the training corpus (e.g. the first minibatch) until you believe it works correctly. Also, make sure that you start early. If your own computer is not fast enough to train a neural network, feel free to use the department's compute servers or [Google Colab](https://colab.research.google.com/).


## Loading the corpus

For this assignment, we will use the `en-ewt` section of the English [Universal Dependencies](https://huggingface.co/datasets/universal_dependencies) dataset. Each token in this dataset has been annotated with a POS tag from the [Universal POS tagset](https://universaldependencies.org/u/pos/).

Use the [load_dataset](https://huggingface.co/docs/datasets/load_hub) to download `en-ewt` from the Huggingface dataset hub. You can use `universal_dependencies` as the "path" and `en-ewt` as the "name".

Explore the dataset, e.g. by counting the instances in the train, validation, and test set. Read the first couple of sentences with their associated POS tags (in the `upos` feature), and store the list of possible POS tags in a variable.


## Tokenization

RoBERTa comes with its own [tokenizer](https://huggingface.co/docs/transformers/model_doc/roberta#transformers.RobertaTokenizerFast), which can split words into subword units to avoid out-of-vocabulary issues. Install the RoBERTa tokenizer as explained in the documentation (note [this detail](https://discuss.huggingface.co/t/bpe-tokenizers-and-spaces-before-words/475)).

The tokens created by the RoBERTa tokenizer therefore don't necessarily match the tokens in the dataset; the sequence of POS tag labels will typically be shorter than the sequence of input tokens, and we have to match them up again.

Use the following function, inspired by [this tutorial](https://colab.research.google.com/github/huggingface/notebooks/blob/main/examples/token_classification.ipynb#scrollTo=n9qywopnIrJH), to tokenize the data and create a `labels` feature that assigns a POS tag to the first token for each word:

```python
def tokenize_and_align_labels(examples, label_all_tokens=False, skip_index=-100):
    tokenized_inputs = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True, padding=True) 
    labels = []
    
    for i, label in enumerate(examples["upos"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids : list[int] = []
        for word_idx in word_ids:
            # Special tokens have a word id that is None. We set the label to -100 so they are automatically
            # ignored in the loss function.
            if word_idx is None:
                label_ids.append(skip_index)

            # We set the label for the first token of each word.
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])

            # For the other tokens in a word, we set the label to either the current label or -100, depending on
            # the label_all_tokens flag.
            else:
                label_ids.append(label[word_idx] if label_all_tokens else skip_index)

            previous_word_idx = word_idx

        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs
```

This function wants a slice of a dataset as input in the `examples` variable. For instance, if you loaded the corpus into `datasets`, you could pass `datasets["train"][:5]`. It will then tokenize the sentences in this dataset and will assign a POS tag ID (a number between 0 and 17) to the first token from each word. It will assign the ID -100 to all other tokens to indicate that this token doesn't get a POS tag of its own. You can later ignore POS tags with ID -100 in the computation of the loss function and accuracy.

Note that the function relies on a global variable called `tokenizer` containing the tokenizer.

Tokenize a piece of the training corpus. Compare the original sentence to the tokenized sentence, and check that the POS tags are correctly assigned to the first tokens of the words. To do this, write code to convert the POS tag IDs into human-readable POS tags and print the tokenized first five sentences of the training set, together with their human-readable POS tags.


## Data loading

You now have a function to tokenize a Huggingface dataset, but for your training loop, you will want a Pytorch [DataLoader](https://pytorch.org/docs/stable/data.html) that returns batches of training instances. Fortunately, you can easily [convert a dataset into a DataLoader](https://huggingface.co/docs/datasets/v1.13.0/use_dataset.html).

Use Huggingface's [map](https://huggingface.co/docs/datasets/v2.14.5/en/package_reference/main_classes#datasets.Dataset.map) function to tokenize the entire training set. Then follow the tutorial above to convert the tokenized training set into a DataLoader. 

While you're at it, group your training instances into [minibatches](https://machinelearningmastery.com/gentle-introduction-mini-batch-gradient-descent-configure-batch-size/) when you create the DataLoader; then each time you obtain a new element from the DataLoader when you iterate over it, you will obtain a tensor that represents the entire minibatch. As you do this, you need to make sure that all input sentences in the same batch are of the same length. You can achieve this by allowing the `map` function to pad them with dummy tokens. 

Note that the dataset then contains both the `input_ids` feature as before and an `attention_mask` feature that tells you which tokens are real tokens and which ones were added in the padding step. Make sure you pass the `attention_mask` as input to RoBERTa so it handles them correctly in its internal computations.

Try out the DataLoader by iterating over a few elements. You should obtain dictionaries with the keys `input_ids`, `attention_mask`, and `labels`. Its values should be Pytorch [LongTensors](https://pytorch.org/docs/stable/tensors.html) of shape `(batch size, seqlen)`, where `seqlen` is the length of the (padded) sequences in each batch. Notice that `seqlen` can have different values for different batches. Print the first batch.


## Defining your neural model


## Training


## Evaluation



## Where to go from here

The model we implemented above is very simple, and probably not the most accurate model you can build with RoBERTa. Here are some ideas for improving the accuracy; feel free to try out your own.

- Use multiple linear layers rather than just one, separated by a nonlinearity.
- Replace the linear layers by an LSTM or transformer layer.
- Finetune RoBERTa directly; this will probably be much slower to train because RoBERTa has far more parameters than our little linear layer.

