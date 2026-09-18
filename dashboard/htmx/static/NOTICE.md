# Bundled HTMX runtime

`htmx.min.js` is the unmodified distribution file from `htmx.org@1.9.10`,
the version already used by the dashboard. It is served locally so the
dashboard does not depend on a browser request to a public CDN.

- Upstream package: https://registry.npmjs.org/htmx.org/-/htmx.org-1.9.10.tgz
- npm integrity: `sha512-UgchasltTCrTuU2DQLom3ohHrBvwr7OqpwyAVJ9VxtNBng4XKkVsqrv0Qr3srqvM9ZNI3f1MmvVQQqK7KW/bTA==`
- npm shasum: `63c67e1e7a447086a3119c156f08722c624aacac`
- `htmx.min.js` SHA256: `b3bdcf5c741897a53648b1207fff0469a0d61901429ba1f6e88f98ebd84e669e`
- `LICENSE.htmx` SHA256: `aaf7cde8da1892839eb8045213df5bbe555ffd6fdf6fdc74ca21f9c5848cea2f`

The upstream license is preserved in `LICENSE.htmx`. The adjacent `search.js`
is this repository's own search error handling, not part of the upstream SDK.
