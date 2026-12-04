# Feature decisions: project compared with project_6732

Status values: keep, exclude, convert (replaced by a new feature).

## project

| Feature | Status | Reason |
|---|---|---|
| age | convert | U-shape relation with y (21.5 %, 10.0 % and 45.2 % for 25 or younger, 26 to 60 and above 60), replaced by age_group |
| job | keep | chi-square 805, mutual information 0.010; student 32 % and retired 26 % compared with blue-collar 7 % |
| marital | keep | weak but passes the rule (mutual information 0.0014); single 13.9 % compared with about 10 % |
| education | keep | weak but passes the rule (mutual information 0.0024); level illiterate merged into basic.4y for valid chi-square counts |
| default | keep | unknown subscribes at 5.3 % compared with 12.8 %; level yes (2 rows) merged into unknown |
| housing | exclude | no relation to y (chi-square p-value 0.26) |
| loan | exclude | no relation to y (chi-square p-value 0.92) |
| contact | keep | cellular 14.7 % compared with telephone 5.2 %; chi-square 696 |
| month | keep | subscribe rate from 6 % to 50 % by month; chi-square 2,431 |
| day_of_week | exclude | p-value 0.031 but mutual information only 0.0002; rates 10.4 % to 12.0 %, effect too small |
| duration | exclude | known only after the call ends |
| campaign | exclude | counts the calls of this campaign, not known at the start of the campaign |
| pdays | convert | 96.3 % coded 999, too much missing as a number; replaced by pdays_recorded (65 % compared with 9 %) |
| previous | keep | correlation 0.23, mutual information 0.019; more earlier contacts mean a higher subscribe rate |
| poutcome | keep | success subscribes at 66 %; strongest categorical feature (mutual information 0.031) |
| emp.var.rate | convert | correlation 0.91 to 0.97 with euribor3m and nr.employed; the 5 economic indicators are replaced by PC1 to PC3 |
| cons.price.idx | convert | part of the economic indicator group, replaced by PC1 to PC3 |
| cons.conf.idx | convert | part of the economic indicator group, replaced by PC1 to PC3 |
| euribor3m | convert | correlation 0.95 to 0.97 with the other two, replaced by PC1 to PC3 |
| nr.employed | convert | correlation 0.91 to 0.95 with the other two, replaced by PC1 to PC3 |

Final set: 13 features (previous, PC1, PC2, PC3, age_group, poutcome, pdays_recorded, month, contact, job, default, education, marital).

## project_6732

| Feature | Status | Reason |
|---|---|---|
| age | convert | U-shape relation with y (24.0 %, 10.1 % and 45.5 % for below 25, 25 to 60 and above 60), replaced by age_group |
| job | keep | chi-square 961.2; student and retired subscribe more |
| marital | keep | chi-square 122.7, weak |
| education | keep | chi-square 193.1; no level merged |
| default | keep | unknown subscribes at 5.2 % compared with 12.9 %; level yes (3 rows) merged into unknown |
| housing | exclude | chi-square p-value 0.058, not significant |
| loan | exclude | chi-square p-value 0.579, not significant |
| contact | keep | cellular about 15 % compared with telephone about 5 %; chi-square 862.3 |
| month | keep | chi-square 3,101.1; acts as a stand-in for the time period |
| day_of_week | exclude | p-value passes only because of the large sample; chi-square 26.1, very low |
| duration | exclude | known only after the call ends (leakage) |
| campaign | exclude | the number of calls is unknown before calling, and it includes the last call |
| pdays | exclude | 999 has two meanings, and the information duplicates poutcome |
| previous | convert | 86 % are 0 and values 4 to 7 are rare; replaced by previous_group (0, 1, 2 or more: 8.8 %, 21.2 %, 50.0 %) |
| poutcome | keep | success subscribes at about 65 %; highest chi-square (4,230.5) |
| emp.var.rate | convert | correlation 0.91 to 0.97 with euribor3m and nr.employed; the 5 economic indicators are replaced by PC1 to PC3 |
| cons.price.idx | convert | part of the economic indicator group, replaced by PC1 to PC3 |
| cons.conf.idx | convert | part of the economic indicator group, replaced by PC1 to PC3 |
| euribor3m | convert | correlated with emp.var.rate and nr.employed, replaced by PC1 to PC3 |
| nr.employed | convert | correlated with emp.var.rate and euribor3m, replaced by PC1 to PC3 |

Final set: 12 features (PC1, PC2, PC3, job, marital, education, default, contact, month, poutcome, age_group, previous_group).

## Differences

| Feature | Status | Reason |
|---|---|---|
| pdays | project: convert, project_6732: exclude | project keeps the 999 or not information as pdays_recorded, since it differs from poutcome in 113 failure rows that subscribe at 51 % compared with 13 %; project_6732 treats it as a duplicate of poutcome |
| previous | project: keep, project_6732: convert | project keeps the count as a number; project_6732 groups it into 0, 1, 2 or more, and notes previous_group 0 is the same rows as poutcome nonexistent |
| education | both keep | project merges illiterate into basic.4y because its expected count is below 5; project_6732 keeps all levels |
| !age | both convert | bins differ: project uses 25 or younger, 26 to 60, above 60; project_6732 uses below 25, 25 to 60, above 60 |
| all features | method | project bases every decision on the training set only; project_6732 uses the full dataset, so the test rows also influence the feature decisions |

Same decision in both: duration, campaign, housing, loan and day_of_week excluded; the 5 economic indicators converted to PC1 to PC3; job, marital, contact, month, poutcome and default kept, with default yes merged into unknown.
