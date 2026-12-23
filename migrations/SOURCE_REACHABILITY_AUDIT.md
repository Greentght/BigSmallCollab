# Migration source reachability audit

Reachability was checked with the full unified repository history using git rev-list --objects HEAD. The nested migration commit IDs are not present in the unified object database, while many matching source blobs are reachable from earlier main-repository commits. The supplement keeps explicit source paths and file modes for reproducible restoration.

| Host | Source path occurrences | Unique blobs | Reachable from main history | Recoverable before supplement | Previously missing blobs | Previously missing bytes | Added source path entries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60022 | 12783 | 1035 | 621 | 763 | 272 | 3271296 | 814 |
| 7002 | 1452 | 927 | 480 | 722 | 205 | 2492642 | 206 |

The 60022 supplement adds explicit paths for both history-reachable sources and content missing from the prior archive chain. It retains 814 canonical source entries, including 272 blobs that were not reachable from the initial archive or main history.

The 7002 supplement retains 206 canonical source entries. Of these, 205 content blobs were absent from the prior archive chain and main history. One additional tree entry records a file mode for a blob already reachable in main history.

The reachability manifests include a main-history path where Git can identify one. All occurrence targets were verified against the exact Git blob ID and file mode. No experiment or training was run.
