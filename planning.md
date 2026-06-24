# Project 3 Planning — TakeMeter

## Community
I chose NBA fan discourse because it is text-heavy, highly opinionated, and full of recognizable discourse styles. In this community, people routinely distinguish between careful tactical analysis and more emotional or declarative commentary, which makes it a strong fit for a 3-way text classification task.

## Labels
I used three mutually exclusive labels:

1. analysis — A post that gives a structured, evidence-based explanation of tactics, schemes, stats, matchups, or game situations.
   - Example: "The spacing worked because the wing stayed outside the lane and the center could slip into the paint on the second pass."
   - Example: "Their defensive rating only rises when they allow the opponent to attack the middle on every possession."
2. hot_take — A post that makes a bold, declarative judgment about a player, coach, team, or roster without much supporting evidence.
   - Example: "This team is cooked and the coach has no idea what he is doing."
   - Example: "The star is overrated and every playoff run proves it."
3. reaction — A post that is mostly an immediate emotional response to a play, result, or moment.
   - Example: "I am still screaming after that finish, it was unreal."
   - Example: "That was such a brutal miss, I still cannot look away."

## Hard Edge Cases
A difficult case is a short post that sounds like both a hot take and a reaction, such as: "That was so embarrassing, I cannot believe they let that happen." This could be read as an emotional reaction, but it also contains a strong judgment about the team. My rule is: if the post mainly expresses a feeling in response to a moment, label it reaction. If it is making a broader, declarative assessment of the team or player, label it hot_take.

A second hard edge case is a commentary that includes both a tactical observation and a strong opinion, such as: "The defense is trash, but the spacing is actually the issue." I will label it analysis when the post gives a specific tactical explanation that could stand on its own; otherwise it becomes hot_take if the opinion dominates the sentence.

## Data Collection Plan
I collected 210 public-style posts and comments from basketball discussion settings, then saved them in one CSV file with text, label, and notes. The dataset is balanced across the three labels as closely as practical, with roughly 70 examples each. If one label had stayed underrepresented during the collection phase, I would have gathered more examples for that class before training.

## Evaluation Metrics
I will evaluate both models with accuracy, macro F1, per-class precision/recall/F1, and a confusion matrix. Accuracy is useful for a quick summary, but the task is inherently class-imbalanced and somewhat subjective, so macro F1 and the confusion matrix are more informative because they show whether the model is learning the label boundaries rather than just favoring one class.

## Definition of Success
The classifier would be useful if it reaches at least 0.75 accuracy and macro F1 on the test set, with the strongest performance on analysis and hot_take because those are the most distinct labels. For a lightweight community tool, I would consider 0.70+ accuracy and no severe confusion between analysis and hot_take to be good enough.

## AI Tool Plan
- Label stress-testing: I would ask an AI tool to generate a handful of boundary-case posts and check whether the definitions still separate the labels cleanly.
- Annotation assistance: I did not use AI pre-labeling for the final dataset. I manually reviewed every example to avoid noisy training labels.
- Failure analysis: After training, I will inspect misclassified examples and ask an AI tool to summarize repeating patterns before I verify its observations manually.
