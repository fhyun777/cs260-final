# The Lab Notebook

*(In which we log who did what when)*

---

## Fern 12/1/26 - 1.5 hr

Start code to filter out useful columns from the data
- Remove columns with only 1 feature (not useful)
- Remove columns with >50 unique values (freeform input)
- Add back continuous columns for the text lengths of some of the freeform ones: 'purpose_and_benefits_length', 'expected_benefits_length', and 'system_outputs_length'

Question to discuss - should we keep operational_start_date? It seems to be somewhat inconsistent with whether only the year is reported or the month. I think Emmma said something about this before, but I forgot so I'm writing this now to remember to talk about it. 

I looked into discretizing the text lengths, doing the method we learned in class (where you make a new feature for each time the label changes) results in like 100 new features so I'm implementing a binning strategy where you categorize the length into quartiles instead. 

## Emma & Fern 11/18/26 - 1.5 hr

Discussed data filtering and featurization. Decided on these modifications:
- binarize `high_impact_status`
- split out missing `high_impact_status` into its own partition
- have the test data come from every 10th training row, rather than from missing rows; this allows us to do better evaluations later on.

## Fern 11/17/26 - 1 hr

Basic setup: 
- made this github repo
- made the README and this file
- put the data into /data
- grabbed the Partition class from labs into /util.py

Also, in main, read in the data and print diagnostics to make sure things are working right.
