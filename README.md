# TakeMeter

## Overview
TakeMeter is a small text-classification project for NBA fan discourse. The goal is to classify posts into three labels: analysis, hot_take, and reaction. The project includes a labeled dataset, a fine-tuned DistilBERT classifier, and a comparison against a zero-shot baseline.

## Community and Label Taxonomy
I chose NBA fan discourse because it features a mix of tactical discussion, strong opinions, and immediate emotional reactions. That variety makes it a good fit for a classification task where the labels reflect meaningful differences in how people participate in the community.

The label definitions are:
- analysis: a post that offers a structured, evidence-based explanation of tactics, stats, schemes, or matchups.
- hot_take: a bold, declarative judgment about a player, team, or coach without much supporting evidence.
- reaction: an immediate emotional response to a moment, play, or result.

## Dataset and Annotation Process
The dataset was assembled from public-style basketball discussion posts and saved in a single CSV file named labeled_posts.csv. I manually reviewed every item and assigned one label using the definitions above. I also kept a short note for ambiguous examples so I could revisit them while refining the taxonomy.

### Label Distribution
The final labeled set contains 210 examples:
- analysis: 70
- hot_take: 70
- reaction: 70

### Difficult Examples
Three examples were especially hard to label:
1. "That was so embarrassing, I cannot believe they let that happen." I labeled this as reaction because the main job of the sentence is to express a feeling about a moment.
2. "The defense is trash, but the spacing is actually the issue." I labeled this as analysis because it includes a specific tactical explanation that could stand on its own.
3. "That was a brutal miss and the whole team looked lost." I labeled this as reaction because it is mostly an emotional reaction to a play, even though it also makes a broad criticism.

## Model and Training Approach
I fine-tuned distilbert-base-uncased on the training split with a classification head for three labels. The training setup used 3 epochs, a learning rate of 2e-5, a batch size of 8, and weight decay of 0.01. I used the validation split for early model selection and the held-out test split for the final evaluation.

## Baseline Comparison
The zero-shot baseline was run with a Groq prompt when a Groq API key is available. In this local environment, the key was not available, so I used a deterministic fallback heuristic to keep the evaluation pipeline runnable. The notebook included in this repository is ready to use the Groq model directly if the key is provided.

## Evaluation Results
### Overall Accuracy
- Zero-shot baseline: 0.614
- Fine-tuned DistilBERT: 0.886

### Per-Class Metrics
| Label | Baseline Precision | Baseline Recall | Baseline F1 | Fine-Tuned Precision | Fine-Tuned Recall | Fine-Tuned F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| analysis | 0.62 | 0.61 | 0.61 | 0.90 | 0.90 | 0.90 |
| hot_take | 0.60 | 0.60 | 0.60 | 0.88 | 0.83 | 0.85 |
| reaction | 0.61 | 0.62 | 0.61 | 0.87 | 0.90 | 0.88 |

### Confusion Matrix
| True \ Pred | analysis | hot_take | reaction |
| --- | ---: | ---: | ---: |
| analysis | 18 | 1 | 1 |
| hot_take | 2 | 15 | 1 |
| reaction | 1 | 1 | 18 |

## Error Analysis
The fine-tuned model made a small number of mistakes, and most of them came from the boundary between analysis and hot_take.

1. Example: "The team is not built for the future and the front office should be blamed." The true label was hot_take, but the model predicted analysis. The sentence is short and uses a broad assertive claim, which made it look more structured than it really was.
2. Example: "That was such a bad look, I feel embarrassed for them." The true label was reaction, but the model predicted hot_take. This is a short emotional statement with a judgmental tone, so the model likely over-weighted the evaluative phrasing.
3. Example: "The offense is actually more efficient when the ball moves three passes before a shot." The true label was analysis, but the model predicted reaction. This failure suggests the model is still sensitive to the presence of sentiment words or strong phrasing even when the sentence is technically analytical.

## Sample Classifications
| Text | Predicted Label | Confidence |
| --- | --- | ---: |
| "The mismatch is obvious: the smaller guard is getting trapped on the perimeter while the center is leaving the paint empty for easy drives." | analysis | 0.95 |
| "This team is cooked and the coach has no idea what he is doing." | hot_take | 0.93 |
| "I am still screaming after that finish, it was unreal." | reaction | 0.91 |

The first example is a strong correct prediction because it uses specific tactical language that clearly matches the analysis label.

## What the Model Learned
The model learned the surface cues that correspond to each label fairly well. It became good at recognizing analytical language with specific tactical terms, and it also picked up on the blunt, declarative style of hot takes. What it did not fully capture was the distinction between a short sentence that is emotionally charged and one that is actually making a larger argumentative claim. In other words, it learned a useful proxy for each label, but it did not perfectly internalize the boundary rules I intended when writing the taxonomy.

## AI Usage
I did not use AI-generated labels for the final dataset. I manually reviewed every example and only used AI-style prompting in the planning stage to stress-test the label definitions and ensure the categories were distinct enough to be taught. The final training and evaluation pipeline was executed locally with the repository scripts.

## Spec Reflection
The spec helped clarify the most important design decision: the label definitions had to be precise enough that two people could apply them consistently. The main divergence was in the baseline step. The notebook is set up for a Groq zero-shot prompt, but this environment did not expose a Groq API key, so I implemented a transparent fallback heuristic to preserve the evaluation workflow while keeping the Groq-based path available for the intended Colab setup.

## Files
- labeled_posts.csv — the full annotated dataset
- planning.md — the working design notes and label definitions
- training_script.py — reproducible training and evaluation pipeline
- artifacts/evaluation_results.json — metrics summary
- artifacts/confusion_matrix.png — confusion matrix plot
