In this assignment, you will reimplement the part-of-speech tagger from an [earlier exercise](https://github.com/coli-saar/cl/wiki/Assignment:-POS-tagging-with-HMMs) with neural networks. We will use the [Pytorch](https://pytorch.org/) library and make extensive use of prepackaged datasets and pretrained models from [Huggingface](https://huggingface.co/). More specifically, we will implement a very simple tagging model that just puts a linear layer on top of [XLM-RoBERTa](https://huggingface.co/docs/transformers/model_doc/xlm-roberta), an optimized, crosslingual variant of BERT that is trained on 100 languages. 

Below, I am giving you detailed instructions to help you navigate these more complicated libraries. You are welcome to ignore my instructions if you are a Pytorch expert, but please make sure that (a) you use the dataset specified below, (b) you use the standard Pytorch training loop (and not the more compact code offered e.g. by the [Huggingface Trainer](https://huggingface.co/docs/transformers/main_classes/trainer) class), and (c) the tutors can clearly distinguish the pieces of the code that take care of the four following steps:

- Data loading and tokenization: 15 points
- Defining the neural model: 30 points
- Training: 35 points
- Evaluation (on the development set): 20 points

Of course you are also welcome to simply follow the instructions below.

There are a lot of tutorials on implementing neural tagging models on the Internet. You are welcome to read and watch them, but please submit code that is your own and not copied or LLM-generated. Be aware that an online tutorial may be based on older versions of Pytorch or Huggingface than yours, so they may no longer work.

Finally, be aware that training a neural network is time-intensive. On my laptop, one epoch of training takes a few minutes, and a complete training run takes up to an hour. Consider developing and debugging your code on a subset of the training corpus (e.g. the first minibatch) until you believe it works correctly. Also, make sure that you start early. If your own computer is not fast enough to train a neural network, feel free to use the department's compute servers or [Google Colab](https://colab.research.google.com/).



## Loading the corpus

For this assignment, we will use the `de_gsd` section of the German [Universal Dependencies](https://huggingface.co/datasets/universal-dependencies/universal_dependencies) dataset. Each token in this dataset has been annotated with a POS tag from the [Universal POS tagset](https://universaldependencies.org/u/pos/).

Use the [load_dataset](https://huggingface.co/docs/datasets/load_hub) function to download `de_gsd` from the Huggingface dataset hub. 

```python
from datasets import load_dataset

dataset = load_dataset("universal-dependencies/universal_dependencies", "de_gsd", revision="2.19")
```

This gives you a `DatasetDict` with three splits, called `train`, `dev`, and `test`.

Explore the dataset, e.g. by counting the instances in the train, dev, and test set. Read the first couple of sentences with their associated POS tags (in the `upos` feature).

The POS tags are stored as strings, such as `"NOUN"`, but your neural model will need to work with numbers. Collect all POS tags that occur in the training set, sort them, and store them in a list `tagset`. Then build a dictionary `tag2id` that maps each tag to its position in `tagset`. Build `tagset` from the full training set, even if you later debug on a subset, so that the tag IDs don't change. You should find the 17 tags of the Universal POS tagset.


## Tokenization

XLM-RoBERTa comes with its own [tokenizer](https://huggingface.co/docs/transformers/model_doc/xlm-roberta#transformers.XLMRobertaTokenizer), which is based on [SentencePiece](https://github.com/google/sentencepiece) and can split words into subword units to avoid out-of-vocabulary issues. You can load it with `AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")`. Note that other language models, such as BERT and the original RoBERTa, use different tokenizers, so advice you find on the Internet about their tokenizers (e.g. about `add_prefix_space`) does not necessarily apply to XLM-RoBERTa.

The tokens created by the XLM-RoBERTa tokenizer therefore don't necessarily match the tokens in the dataset; the sequence of POS tag labels will typically be shorter than the sequence of input tokens, and we have to match them up again.

Use the following function, inspired by [this tutorial](https://colab.research.google.com/github/huggingface/notebooks/blob/main/examples/token_classification.ipynb#scrollTo=n9qywopnIrJH), to tokenize the data and create a `labels` feature that assigns a POS tag to the first token for each word:

```python
def tokenize_and_align_labels(examples, label_all_tokens=False, skip_index=-100):
    tokenized_inputs = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True)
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
                label_ids.append(tag2id[label[word_idx]])

            # For the other tokens in a word, we set the label to either the current label or -100, depending on
            # the label_all_tokens flag.
            else:
                label_ids.append(tag2id[label[word_idx]] if label_all_tokens else skip_index)

            previous_word_idx = word_idx

        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs
```

This function wants a slice of a dataset as input in the `examples` variable. For instance, if you loaded the corpus into `dataset`, you could pass `dataset["train"][:5]`. It will then tokenize the sentences in this dataset and will assign a POS tag ID (a number between 0 and 16, looked up in `tag2id`) to the first token from each word. It will assign the ID -100 to all other tokens to indicate that this token doesn't get a POS tag of its own. You can later ignore POS tags with ID -100 in the computation of the loss function and accuracy.

Note that the function relies on two global variables: `tokenizer`, containing the tokenizer, and `tag2id`, containing the mapping from POS tags to IDs.

Tokenize a piece of the training corpus. Compare the original sentence to the tokenized sentence, and check that the POS tags are correctly assigned to the first tokens of the words. To do this, write code to convert the POS tag IDs into human-readable POS tags and print the tokenized first five sentences of the training set, together with their human-readable POS tags.


## Data loading

You now have a function to tokenize a Huggingface dataset, but for your training loop, you will want a Pytorch [DataLoader](https://pytorch.org/docs/stable/data.html) that returns batches of training instances.

Use Huggingface's [map](https://huggingface.co/docs/datasets/package_reference/main_classes#datasets.Dataset.map) function to tokenize the entire training set. Pass `batched=True`, because `tokenize_and_align_labels` expects a batch of sentences rather than a single one. Also use the `remove_columns` parameter of `map` to remove all of the original columns (`tokens`, `upos`, etc.), so that only the new features `input_ids`, `attention_mask`, and `labels` remain.

Then wrap the tokenized training set in a DataLoader, which groups your training instances into [minibatches](https://machinelearningmastery.com/gentle-introduction-mini-batch-gradient-descent-configure-batch-size/); each time you obtain a new element from the DataLoader when you iterate over it, you will obtain tensors that represent the entire minibatch. All sentences in the same minibatch must have the same length, so the shorter sentences need to be padded with dummy tokens, and their labels with -100. Huggingface's [DataCollatorForTokenClassification](https://huggingface.co/docs/transformers/main_classes/data_collator#transformers.DataCollatorForTokenClassification) does exactly this; pass it to the DataLoader as its `collate_fn`:

```python
from torch.utils.data import DataLoader
from transformers import DataCollatorForTokenClassification

collator = DataCollatorForTokenClassification(tokenizer)
train_loader = DataLoader(tokenized_train, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collator)
```

See [Use with PyTorch](https://huggingface.co/docs/datasets/use_with_pytorch) for more information on combining Huggingface datasets with Pytorch.

It is easiest to start with a batch size of 1 (one sentence per minibatch), because then the linear algebra in your model is easier to think about. Increasing the batch size up to the limit that your CPU or GPU can handle will make training much faster. The bottleneck on a GPU is usually the GPU's memory.

Note that each batch contains both the `input_ids` feature and an `attention_mask` feature that tells you which tokens are real tokens and which ones were added in the padding step. Make sure you pass the `attention_mask` as input to XLM-RoBERTa so it handles them correctly in its internal computations. 

Try out the DataLoader by iterating over a few elements. You should obtain dictionaries with the keys `input_ids`, `attention_mask`, and `labels`. Its values should be Pytorch [LongTensors](https://pytorch.org/docs/stable/tensors.html) of shape `(batch size, seqlen)`, where `seqlen` is the length of the (padded) sequences in each batch. Notice that `seqlen` can have different values for different batches. Print the first batch.


## Defining your neural model

In this assignment, we will implement a very simple neural tagging model. Given a single input sequence **x** of length *n*, we will first apply [XLM-RoBERTa](https://huggingface.co/docs/transformers/model_doc/xlm-roberta#transformers.XLMRobertaModel) to obtain a sequence **h** of hidden states, one for each token in **x**. We will then run each element of **h** through a [Linear](https://pytorch.org/docs/stable/generated/torch.nn.Linear.html) layer, which projects the 768-dimensional XLM-RoBERTa states down to the 17 possible choices of POS tag, obtaining a sequence **y** of *n* logits. Finally, we apply a softmax operation at each position to obtain a probability distribution over POS tags.

In practice, the neatest way to implement such a model is to implement your own subclass of the [Module](https://pytorch.org/docs/stable/generated/torch.nn.Module.html) class from Pytorch. You can set up all the component models (RoBERTa, Linear) in the `__init__` method, and then you implement the `forward` method to transform your model inputs into your model outputs. Here are some notes that may help you:

- It is customary to return not the actual probability distributions (after the application of softmax) from the `forward` method, but only the [logits](https://stackoverflow.com/questions/46218566/pytorch-equivalence-for-softmax-cross-entropy-with-logits). You can then directly pass these logits into the [CrossEntropyLoss](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) loss function for comparison with the gold labels.
- When you train your neural network, the backpropagation algorithm will, by default, attempt to optimize all parameters of your model. In the case of the model sketched above, this includes all of the roughly 280M parameters of XLM-RoBERTa, rather than the roughly 13k of your linear layer. You can set the `requires_grad` attribute of the [Parameter](https://pytorch.org/docs/stable/generated/torch.nn.parameter.Parameter.html)s in XLM-RoBERTa to `False` to "freeze" them and keep them from being optimized; see e.g. [this discussion](https://discuss.pytorch.org/t/passing-a-subset-of-the-parameters-to-an-optimizer-equivalent-to-setting-requires-grad-of-subset-only-to-true/42866). If you store XLM-RoBERTa in an attribute of your Module, e.g. `self.roberta`, you can get its parameters with `self.roberta.parameters()`.
- Note that XLMRobertaModel's [forward](https://huggingface.co/docs/transformers/model_doc/xlm-roberta#transformers.XLMRobertaModel.forward) method accepts an `attention_mask` parameter in which you can pass the attention mask you got from the DataLoader. It returns not a tensor but an object; the hidden states are in its `last_hidden_state` attribute. Attention masks are [explained here](https://huggingface.co/transformers/v2.9.1/glossary.html#attention-mask).
- A very common source of bugs is to pass tensors of the wrong [shape](https://pytorch.org/tutorials/beginner/introyt/tensors_deeper_tutorial.html) to a function. I suggest adding a comment after every line of code that computes a tensor to write down its shape. Print a tensor's `shape` attribute to keep track of whether it has the shape you think it does.

Implement the Module described above, apply it to a minibatch of inputs, and print the outputs. (Note that they will change every time you run the program because the weights in the Linear layer are initialized randomly.)


## Training

Now it's time to train your model. A typical [training loop](https://machinelearningmastery.com/creating-a-training-loop-for-pytorch-models/) in Pytorch looks, schematically, as follows:

```python
loss_function = <create your loss function>
optimizer = <create your optimizer>

for epoch in range(NUM_EPOCHS):
    for batch in dataloader:
        inputs = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        gold_outputs = batch["labels"]

        predicted_logits = model(inputs, attention_mask)
        batch_loss = loss_function(predicted_logits, gold_outputs)

        optimizer.zero_grad()
        batch_loss.backward()
        optimizer.step()
```

The call to the `loss_function` computes the loss of your model's predictions against the gold outputs in the batch. The gradient of this loss with respect to your model parameters is computed in the call to `backward`, and accumulated in a way that will allow the `optimizer` to perform a backpropagation step. Your model's parameters are then updated in the call to `optimizer.step`, and then the next batch of training instances is processed.

Implement this properly for your own model. Here are some tips:

- Typical choices for the loss and optimizer are [CrossEntropyLoss](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) and [Adam](https://pytorch.org/docs/stable/generated/torch.optim.Adam.html). You may need to play around a bit to find a good learning rate for the optimizer. Note that if you change the batch size, you may need to [also adjust the learning rate](https://stackoverflow.com/questions/53033556/how-should-the-learning-rate-change-as-the-batch-size-change).
- Observe that the shape of the tensor that your model returns may not be suitable to be passed directly into the loss function. The [view](https://pytorch.org/docs/stable/generated/torch.Tensor.view.html), [flatten](https://pytorch.org/docs/stable/generated/torch.flatten.html), and/or [transpose](https://pytorch.org/docs/stable/generated/torch.transpose.html) functions may be useful here.
- Make sure that tokens with the label -100 don't contribute to the loss. CrossEntropyLoss ignores them by default (see its `ignore_index` parameter) and averages the loss over all remaining tokens in the minibatch (see its `reduction` parameter).

Plot [learning curves](https://machinelearningmastery.com/learning-curves-for-diagnosing-machine-learning-model-performance/) during training, so you can diagnose whether your model is learning and how well. There are many ways to do this; my favorite right now is [Weights & Biases](https://docs.wandb.ai/quickstart), which is very easy to set up and free for personal use. 

Submit some representative pictures of your learning curves (training and development). Your goal should be to get the training loss close to zero. (A training loss of exactly zero would mean that the model has perfectly memorized the training data.)


## Evaluation

Finally, you should evaluate your model on unseen data. Run your model on the dev set after each epoch of training and report the accuracy. Compare your results to those of the [HMM assignment](https://github.com/coli-saar/cl/wiki/Assignment:-POS-tagging-with-HMMs), and discuss the advantages and disadvantages of the two tagging models.

Some notes:

- You can switch your model to "evaluation mode" by calling its [eval](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.eval) method and calling [no_grad](https://pytorch.org/docs/stable/generated/torch.no_grad.html). This will turn off training-only features such as dropout and suppress the computation of data that is needed for backpropagation, speeding up the `forward` function. Be sure to switch it back to training mode before processing the next batch by calling [train](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.train). See [here](https://majianglin2003.medium.com/train-neural-network-with-pytorch-5231c616d420) for an example.
- When you compute the accuracy, make sure that you only look at tokens where the gold label is not -100, the "no token" label from the `tokenize_and_align_labels` function above.
- You could also evaluate on the test set after you complete training, but this is not required.




## Where to go from here

Congratulations! You have implemented a POS tagger with a neural network. I get just under 95% development accuracy on a typical training run with my own implementation.

However, there is still room for improvement. Feel free to extend the model for extra credit. Here are some ideas that might improve the accuracy:

- Use multiple linear layers rather than just one, separated by a nonlinearity.
- Replace the linear layers by an LSTM or transformer layer.
- Finetune XLM-RoBERTa directly; this will probably be much slower to train because RoBERTa has far more parameters than the linear layer. You can do this by not setting `requires_grad` to False.
- Try your tagger out on [other languages](https://huggingface.co/datasets/universal-dependencies/universal_dependencies) that XLM-RoBERTa supports and compare your results. You can find the list in Appendix A of [the XLM-RoBERTa paper](https://arxiv.org/abs/1911.02116).
- Optimize your hyperparameters to see if you can improve the accuracy.

Furthermore, while you can probably train such a small model on the CPU, you could also try out [training on the GPU](https://wandb.ai/wandb/common-ml-errors/reports/How-To-Use-GPU-with-PyTorch---VmlldzozMzAxMDk) if you have one. If you want to train on a modern Mac (with Apple Silicon, e.g. the M1 chip), you can use the [MPS backend](https://pytorch.org/docs/stable/notes/mps.html).



