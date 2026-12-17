# Body comparison / Astra
Frozen E17 port against previous-frame copy and standard GRUCell.
Same original Isaac files/order, inputs, zero-initialized displacement
head, Adam defaults, one-step detach and pre-update scoring. GRU width
16 selected analytically for persistent tensor bytes within 5 percent,
including gradients and optimizer. Compare 17001-6, no tuning. Require
lower MSE than both on both streams in 5/6. Time and bytes separately,
no equivalent FLOP claim. E17 failure already known. No new E entry.

Post hoc after GRU: zero the fast matrix before each prediction, keep inverse and optimizer live. No tuning or promotion. This changes later gradients too.
