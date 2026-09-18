# Feature acceptance evidence: ID165 file_based_ipc_for_workers

Generated trusted acceptance evidence for the production `IPCWorker` library interface. The run used real temporary filesystem command/response directories and fresh Python worker processes where cross-process exchange was relevant. No provider, network, schema, source, or database publication was used.

The production manifest importer accepted `manifest.json` in validation-only mode; see `import-validation.json`.

Scope boundary: `IPCWorker` is a filesystem IPC primitive. It generates UUID filenames and does not use payload request IDs as paths. It does not enforce tenant membership or sandbox arbitrary caller-supplied directory arguments internally, so tenant isolation is proven only for the documented caller pattern of separate tenant-scoped directories.
