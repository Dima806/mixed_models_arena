# Mixed Models 101: Your Best Store Is Probably Your Smallest

Ranking groups by raw average is a sample-size lottery. Partial pooling fixes the leaderboard and gives a brand-new group an honest number on day one.

I simulated 200 stores so I would know each one's true performance, then ranked them by their average the way every regional report does. Fourteen of the top twenty were smaller than the median store (half the chain is bigger, half smaller), lifted by luck more than by performance.

You have built this leaderboard: stores, reps, clinics, or ad campaigns sorted by their average, winners circled, the rest flagged. It looks fair because it is only arithmetic, and that arithmetic rewards whichever group had the least data. A group's average carries noise, the random ups and downs unrelated to real quality, and the less data a group has, the further its average can drift. Put everyone on one list and the smallest groups take both extremes.

Most of us then reach for one of two habits. Pool everything into a single model and you get one chain-wide number that hides the differences you were asked about. Fit a separate model per group and you get the leaderboard above, where small groups swing wildly. Stores do differ, just not as much as their raw averages claim. Neither habit admits that.

**At the extremes, a raw-average ranking is driven by sample size as much as by quality. The groups with the least data land at both ends, so the apparent best performer is often just the smallest.**

To put numbers on it I set the truth myself: 200 stores across 5 regions, each with a true sales level and promotion lift (its boost in sales when on promotion) I chose up front. The traffic is lopsided: a few flagships logged hundreds of visits, some recently opened stores as few as three, about 7,000 in all. Because I set those levels, I can score any ranking against them.

Rank the stores by average sales (the metric plotted here) and here is the top twenty, each bar labelled with its sample size, the number of visits behind it.

![01_raw_leaderboard.png](outputs/figures/01_raw_leaderboard.png)

The orange bars, fourteen of the twenty, mark the smaller-than-median stores. They are not the chain's best. Their averages just had the most room to swing high on a few lucky visits. I planted quality independently of traffic, so here the extremes are pure luck; real data may add a genuine size-quality link, but small stores still swing wider either way.

## Why the smallest stores win the extremes

![01_mean_vs_size.png](outputs/figures/01_mean_vs_size.png)

Plot each store's average against its sample size and the cloud fans out on the left and tightens on the right. (The horizontal axis is spaced 1, 10, 100, so the small stores do not pile up.) A group average has a variance, a measure of how much it bounces from sample to sample, and that variance shrinks as the sample grows. **A store with a dozen visits sits in the wide mouth of the funnel. A store with hundreds sits down in the narrow neck.** The extreme averages keep belonging to the stores with the least data, the same effect that lands tiny schools at both the top and bottom of exam rankings.

Now score the two habits against the truth with mean squared error: the average squared gap from the truth, lower is better. Complete pooling (every store on the chain average) scores 175 and erases every real difference. No pooling (every store on its own average) scores 50, decent only because most stores are well-measured. Its damage is all in the small stores at the two ends.

## The fix is to pool, but only partly

Partial pooling places each store's estimate between its own noisy average and the chain average, and lets the data decide where:

```
estimate = w * store_average + (1 - w) * chain_average
w        = between_variance / (between_variance + within_variance / n)
```

The weight w is the share of its own average a store keeps, and n is its number of visits. Few visits means a noisy average, a small w, and a hard pull toward the chain average. A flagship has w near one and keeps its own number. This pulling-in is called shrinkage. Both variances come from the data: between-variance is how much stores differ, within-variance the bounce inside one store. Specialists will know the same idea as James-Stein estimation, ridge regression and regularization, with the noise-to-signal ratio as the ridge penalty; skip that if it is new.

![02_weight_curve.png](outputs/figures/02_weight_curve.png)

The three-visit store keeps 44 percent of its own average. The one with nearly four hundred keeps essentially all of it. A brand-new store keeps nothing and starts at the chain average.

## Partial pooling beats both bad options

![02_recovery_mse.png](outputs/figures/02_recovery_mse.png)

**Against the planted levels, partial pooling scores 35, below complete pooling (175) and no pooling (50).** The gain is uneven: for stores with twenty visits or fewer, just over half the chain, it cuts the error from 82 to 55, about a third; the largest stores barely move. Shrinkage does cost something: it also pulls in a genuinely excellent small store, but with only a few visits you cannot tell it from a lucky one, so the pull toward the middle is safer on average.

None of this depends on my making the data up. The classic demonstration uses real baseball.

![02_efron_morris.png](outputs/figures/02_efron_morris.png)

Using the 1970 season, Efron and Morris (in a 1975 paper) predicted 18 players' rest-of-season batting averages from their first 45 at-bats (batting average is the fraction of at-bats that are hits). The raw first-45 figures (orange) spread from .156 to .400. Shrinking them toward the group average (blue) pulls the extremes in, closer to what the players actually hit (the crosses), beating the raw averages by a factor of 3.5. Nothing here is tuned to retail. It works on any groups drawn from a common population.

## The mixed model, and how much to pool

I built that estimator by hand to show how little hides in it. The standard tool is a mixed model, also called hierarchical or multilevel: a model for data in groups within groups, visits inside stores inside regions, that estimates each group while borrowing strength from the whole. That nesting is the hierarchy, though here it is a two-level fit: stores pooled toward the chain mean, regions aside. I fit it with statsmodels using REML, the usual way to estimate the variances. Its per-store estimates match the hand-built ones almost exactly: a correlation of 1.000 (on the -1 to 1 scale, essentially a perfect match) and a largest single gap under one point.

![03_variance_components.png](outputs/figures/03_variance_components.png)

The fit also reads off the two variances and together they answer the question the business keeps asking: the intraclass correlation (ICC), the between-store share of all the variation. It is about a fifth here, 0.21 from the hand-built estimator and 0.22 from REML. That share is the dial. A low one tells the model to pool hard. A high one means the stores really differ, so it leaves them alone. Sample size still sets how far each store moves, so even then the biggest barely shrink.

## The promotion that works differently in every store

Shrinkage applies to effects, not only averages. Run a promotion and its lift differs by store, and the trap returns: a store with little promotion history reports a wild one.

![04_slope_shrinkage.png](outputs/figures/04_slope_shrinkage.png)

In orange, each store's lift from its own data alone (by ordinary least squares, a line through its points) runs from far below zero to above sixty, around a planted average of fifteen. In blue, the pooled lift is shrunk toward the chain average by how little promotion data the store has. Pooling cuts the error from 267 to 42, and still recovers the average lift (14.9 against a planted 15) and roughly its store-to-store spread (the fitted between-store SD of lifts, near 7.6 against a planted 8).

## A ranking you can defend

An honest leaderboard shows more than a sorted list of points. Each estimate comes with a give-or-take band.

![05_caterpillar.png](outputs/figures/05_caterpillar.png)

Each store shown is a pooled estimate with a give-or-take band of plus or minus two standard errors (how unsure the estimate is), ordered top to bottom, with the planted truth marked. The truth should land inside the band, widest for the small stores the model knows least about. The clearest change is who drops out of the top twenty: the raw leaderboard crowned seven stores that did not belong on quality (being small is not the same as being bad), a median of four visits each. After pooling, the small stores still in the top twenty are far larger, a median of thirteen visits.

## The store that opened last week

The hardest case for both habits is a brand-new group. You cannot fit a model to six visits, and the store's own average means almost nothing. The hierarchy still has a number on day one.

![05_new_store_convergence.png](outputs/figures/05_new_store_convergence.png)

**With zero visits the estimate is the chain average, with a give-or-take from how much stores vary. Each new visit pulls it toward the store's own level and tightens the band.** Across twenty new stores with six visits each, this beats their own averages, 45 against 67 in squared error. The one condition is that the new store is the same kind of store; a genuinely new format or market is not from this population, and the band would read too tight.

## What to take away

- Ranking by raw average is a sample-size lottery: the extremes fill with the smallest units.
- Partial pooling sits between the two bad options, pulling small groups toward the center and leaving large ones in place. Here it beat both, helping small stores most and barely touching the big ones.
- The ICC reads how much to pool straight off the data.
- A brand-new group still gets a real number right away, the chain average plus whatever its first few observations are worth, with its uncertainty shown.
- Try it on your own groups: rank by average, then again with a mixed model, and see which ones move.

Code, notebooks and a small app:

https://github.com/Dima806/mixed_models_arena

The same shrinkage, seen as plain regularization:

https://github.com/Dima806/regularization_101

How the variances actually get fit:

https://github.com/Dima806/expectation_maximization_101

Fixed versus random effects, within versus between:

https://github.com/Dima806/causal_inference_101

Tags: Data Science, Statistics, Machine Learning, Data Analysis, Python

## References

1. Gelman and Hill, Data Analysis Using Regression and Multilevel/Hierarchical Models (2007), Cambridge University Press
2. Efron and Morris, Data Analysis Using Stein's Estimator and Its Generalizations (1975), Journal of the American Statistical Association
3. Raudenbush and Bryk, Hierarchical Linear Models: Applications and Data Analysis Methods, 2nd edition (2002), Sage
4. Gelman, Multilevel (Hierarchical) Modeling: What It Can and Cannot Do (2006), Technometrics
5. Bates, Machler, Bolker and Walker, Fitting Linear Mixed-Effects Models Using lme4 (2015), Journal of Statistical Software
