# Invalid MNIST-C run

Do not use the digit results in this directory. Ridge received uint8 labels and scikit-learn 1.8.0 encoded the negative target as 255. The files preserve the initial outputs exactly, including automated status fields that predate discovery of the bug. Only the first model was affected. The XNLI outputs in these files were unaffected. See [the correction record](../../docs/external.md#implementation-correction).
