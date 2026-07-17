# 18. Tokenization & Text Processing

Neural networks fundamentally operate on floating-point numbers, vectors, and matrices. They cannot natively read strings of text like `"Hello, world!"`. Before any text can be fed into an RNN, LSTM, or Transformer, it must be mathematically structured, cleaned, and converted into numerical IDs.

This pipeline—from raw, messy string data to clean, integer-mapped tensors—is called **Text Processing and Tokenization**.

---

## 18.1 Text Normalization & Cleaning

Raw text data from the internet is chaotic. It contains invisible control characters, mixed encodings, erratic capitalization, and HTML artifacts.

### Text Cleaning & Normalization

The first step is stripping non-informative noise (like HTML tags) and normalizing the case to reduce the randomness of the vocabulary so the network doesn't have to learn that "Apple" and "APPLE" mean the same thing.

```cpp
// Removes HTML tags and normalizes to lowercase
public void clean_html(char[] input, int in_len, char[] output, int[] out_len) {
    bool in_tag = false;
    int write_idx = 0;
    
    for (int i = 0; i < in_len; i = i + 1) {
        if (input[i] == '<') {
            in_tag = true;
        } else if (input[i] == '>') {
            in_tag = false;
        } else if (in_tag == false) {
            output[write_idx] = input[i];
            write_idx = write_idx + 1;
        }
    }
    out_len[0] = write_idx;
}

// Converts all uppercase ASCII characters to lowercase
public void normalize_lowercase(char[] text, int len) {
    for (int i = 0; i < len; i = i + 1) {
        if (text[i] >= 'A' && text[i] <= 'Z') {
            text[i] = cast<char>(cast<int>(text[i]) + 32); 
        }
    }
}
```

### Unicode Processing

Text is represented using Unicode (typically UTF-8). However, visually identical characters can have different byte representations. **NFKC Normalization** forces all visually and functionally equivalent characters into a strict, single representation.

*Note: Because Unicode code points can exceed the 8-bit `char` limit (255), this step is executed using 32-bit integer arrays.*

```cpp
// Unicode NFKC normalization operates on 32-bit Code Points, NOT 8-bit chars!
// We use int[] to safely represent large Unicode values like 8491 (Å).
public void nfkc_normalize(int[] codepoints, int len) {
    for (int i = 0; i < len; i = i + 1) {
        // Replace specific non-standard Unicode points with standard ones
        if (codepoints[i] == 8491) { // 0x212B (Angstrom sign 'Å')
            codepoints[i] = 65;      // Normalize to standard 'A' (ASCII 65)
        }
    }
}
```

---

## 18.2 Segmentation & Morphological Analysis

Older NLP pipelines heavily relied on linguistic rules to reduce vocabulary size.

* **Sentence Segmentation:** Splitting a large document into individual sentences.
* **Stemming:** A fast, crude, rule-based approach to chop off the ends of words to find their root form.
* **Lemmatization:** A slower, dictionary-based approach that performs full morphological analysis to return the proper root.

```cpp
// Stemming example: Stripping the "ing" suffix if present
public int apply_stemming(char[] word, int len) {
    if (len > 4) {
        if (word[len-3] == 'i' && word[len-2] == 'n' && word[len-1] == 'g') {
            return len - 3; // Truncate length
        }
    }
    return len;
}
```

*Note: Modern Deep Learning largely skips Stemming and Lemmatization in favor of Subword Tokenization.*

---

## 18.3 Vocabulary & The OOV Problem

Historically, tokenization happened at the **Word-Level**, where you scan your entire dataset, find every unique word, and assign it an integer ID.

```cpp
// DJB2 Hash function maps strings to integer hashes
public int lookup_token(char[] word, int len, int[] vocab_hashes, int vocab_size) {
    int UNK_ID = 1; // Standard Out-Of-Vocabulary token ID
    int hash = hash_string(word, len);
    
    for (int i = 0; i < vocab_size; i = i + 1) {
        if (vocab_hashes[i] == hash) return i;
    }
    
    // Word not found in training vocabulary! Fallback to UNK.
    return UNK_ID;
}
```

**The OOV Flaw:** If your vocabulary was built on a dataset of 50,000 words, and the network encounters a newly invented word in production, it will output the `<UNK>` (Unknown) ID. If a sentence becomes `"I bought a new <UNK> today"`, the network loses massive amounts of semantic context.

---

## 18.4 Subword Tokenization (The Modern Standard)

To solve the OOV problem without creating a vocabulary of 5 million words, modern NLP uses **Subword Tokenization**.
The principle is: **Common words stay whole, rare words are split into pieces.**
For example, `unbelievable` might be tokenized as `["un", "##believ", "##able"]`.

### Byte-Pair Encoding (BPE)

The algorithm behind GPT, LLaMA, and RoBERTa. BPE starts with individual characters, finds the most frequently adjacent pair of tokens, and merges them into a new single token. It repeats this until the target vocabulary size is met. Frequent words are merged into a single token; rare words are safely represented by their sub-components.

```cpp
// Simulates one merge pass of BPE on integer token streams
public int apply_bpe_merge(int[] tokens, int len, int pair1, int pair2, int new_id) {
    int write_idx = 0;
    int i = 0;
    
    while (i < len) {
        if (i < len - 1 && tokens[i] == pair1 && tokens[i+1] == pair2) {
            tokens[write_idx] = new_id;
            write_idx = write_idx + 1;
            i = i + 2; // Skip the merged pair
        } else {
            tokens[write_idx] = tokens[i];
            write_idx = write_idx + 1;
            i = i + 1;
        }
    }
    return write_idx; // New sequence length
}
```

### WordPiece & Unigram

* **WordPiece:** Used heavily by Google (BERT). Very similar to BPE, but chooses the pair that most maximizes the likelihood of the language model's training data.
* **Unigram Tokenization:** Used in SentencePiece (ALBERT, T5). Starts with a massive vocabulary and iteratively *prunes* the least useful tokens by evaluating token splits based on negative log-likelihood (`-log(P(t1)) + -log(P(t2))`).

---

## 18.5 Advanced Tokenization Mechanics

### Byte-Level Tokenization

A lingering issue with BPE is that it relies on Unicode characters. If an AI encounters an obscure Japanese Kanji or an Arabic emoji completely absent from its training data, it still won't have the base characters to piece it together.

**The Fix (Byte-Level BPE):** Instead of treating text as Unicode characters, treat it as a sequence of **raw 8-bit bytes** (256 possible values). Every piece of text on earth can be represented using combinations of those 256 bytes, guaranteeing 100% vocabulary coverage with absolutely zero `<UNK>` tokens.

```cpp
// Base vocabulary starts exactly at 0-255.
public void map_to_byte_tokens(char[] text, int len, int[] byte_tokens) {
    for (int i = 0; i < len; i = i + 1) {
        // Complex strings simply become sequences of their underlying bytes.
        byte_tokens[i] = cast<int>(text[i]); 
    }
}
```

### Text Preprocessing Pipelines

To train a model, all of these steps must be orchestrated into a rigid pipeline before the data touches a Tensor.

1. **Clean & Normalize:** Strip noise, lowercase, and handle NFKC.
2. **Subword Tokenize:** Apply BPE/WordPiece to split the words into IDs.
3. **Add Special Tokens:** Inject `[CLS]` (start of sentence) or `[SEP]` (separator).
4. **Padding/Truncation:** Neural networks require fixed-size matrices. Sentences must be padded to batch standard sizes.
5. **Tensor Conversion:** The final array of IDs is cast into an integer Tensor and sent to the Embedding Layer.

```cpp
import { normalize_lowercase } from "./02_text_normalization"
import { map_to_byte_tokens } from "./12_byte_level_tokenization"
import { inject_special_tokens } from "./13_special_tokens_demo"
import { pad_or_truncate } from "./14_padding_and_truncation"

void main() {
    println("--- Full End-to-End Text Preprocessing Pipeline ---");
    
    char[7] raw_text = "Moksha"; // 6 chars + 1 null terminator
    int text_len = 6;
    
    // 1. Normalize
    normalize_lowercase(raw_text, text_len);
    
    // 2. Tokenize (Byte-level)
    int[] tokens = []; resize(tokens, text_len);
    map_to_byte_tokens(raw_text, text_len, tokens);
    
    // 3. Inject Special Tokens ([CLS] ... [SEP])
    int[] spec_tokens = []; resize(spec_tokens, text_len + 2);
    int spec_len = inject_special_tokens(tokens, text_len, spec_tokens);
    
    // 4. Pad / Truncate (Batch standard size = 10)
    int[] padded = []; resize(padded, 10);
    pad_or_truncate(spec_tokens, spec_len, padded, 10);
    
    println(`Final Pipeline Output Tensor:`);
    println(`[${padded[0]}, ${padded[1]}, ${padded[2]}, ${padded[3]}, ${padded[4]}, ${padded[5]}, ${padded[6]}, ${padded[7]}, ${padded[8]}, ${padded[9]}]`);
    // Expected Outputs: [101, 109, 111, 107, 115, 104, 97, 102, 0, 0]
}
```
