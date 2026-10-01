# Share the workbench

The extension is one file, `athena-workbench-<version>.vsix`. In the tree,
`tools/vscode-ath/install` builds it next to the sources.

To give it to someone:

1. Send the `.vsix`.
2. They open their Athena++ tree in VS Code (in WSL on Windows) and run
   **Extensions: Install from VSIX…**, then **Developer: Reload Window**.
3. Their tree needs `ath`: clone the repository, then `./ath setup` and `./ath doctor`.

Nothing else is installed: the extension calls the `ath` of the tree it opens.
