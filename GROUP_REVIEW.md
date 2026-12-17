# Group review before assessment

## What was generated

ChatGPT generated the reference implementation, selected the experimental design, executed the training and tests, drafted the analysis and report, assembled the video from application responses and prepared the repository. The project brief, CSV and GitHub URL were user-supplied. No student contributions are claimed here.

The brief warns that work lacking personal contribution, including generative AI use, may be rejected. Check with the instructor before relying on generated material. If AI-generated deliverables are disallowed, use this only for study and independently create your submission under the course rules. Disclosure alone cannot guarantee acceptance.

## A practical independent investigation

1. Decide what you want to predict. Discuss whether review counts would be available at that point. Write your own justification.
2. Inspect the four repaired rows and the 55 contradictory counts. Choose a policy before evaluating. Record why it is appropriate.
3. Propose a hypothesis. For example, would performance fall if no training author appeared in the test set? Decide which fields define an author and how to handle coauthors.
4. Implement a separate experiment in a new directory. Group by normalized lead author for the outer split and inner folds. Check for overlap. Keep the original results intact. Compare each model to its own training median. Different test samples limit direct comparison.
5. Record the split, number of rows, model settings, MAE, RMSE and examples of large misses. Explain the results in your own words. Keep genuine dated notes and commits of each member's work.
6. Demonstrate the application in a browser with a different example. Show the typed values and returned prediction. Verify the estimate against the CSV and explain the error.

## Questions to discuss

- Why would a random row split risk overestimating performance?
- What does an MAE of 0.177 mean for an individual book?
- Why does the lowest RMSE belong to a different candidate during validation?
- Which title information is lost when a new word is absent from the vocabulary?
- How can a model have a low MAE but explain only 27% of test variance?

## Suggested question for the instructor

Could you clarify whether we may use an AI-generated worked example for study, what assistance is permitted in the assessed code and report, and how we should disclose any permitted use?

## Final checks

Each student should verify the required Python pipeline, complete application and model, 5–10 page PDF with working GitHub link, short demo video, and accessible repository with README and requirements. Confirm that each member can explain their actual contribution and that any assistance is reported accurately.
