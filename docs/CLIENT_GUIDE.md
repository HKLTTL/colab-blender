# Using GPU Bridge from another application

The bridge and its clients stay independent: a client is any program that speaks HTTP. It needs a base URL and a
token, no code or Python package from this repository. Endpoints, schemas and errors: [GPU_BRIDGE.md](GPU_BRIDGE.md#rest-api).

## Rules for clients

- Call the bridge from a server or a build tool. Never ship the token to browsers or game clients.
- Treat generation as offline work: submit, poll every few seconds, download, verify `sha256`, then store the file
  yourself. Artifacts expire after 7 days by default, and the bridge may be offline at any time.
- Derive `idempotencyKey` from the content and an attempt number. Start a new attempt only when `error.retryable` is
  true, with a maximum.
- On `OUTPUT_TOO_LONG` or `OUTPUT_TOO_LARGE`, shorten the text.

## Testing with Colab

The bridge drives Colab through a signed-in Chrome, so it runs on **your own PC**, not on a server. This is for
your own tests: Colab's terms rule out using it as the backend of a live service ([details](COLAB.md#terms)).

On the PC, in this repository:

1. Follow [COLAB.md](COLAB.md): bucket and key in `.env`, then `gpu-bridge colab login` and
   `gpu-bridge colab check --live`.
2. Add a [voice profile](GPT_SOVITS.md#voice-profiles), then run `gpu-bridge doctor gpt-sovits`.
3. Allow this one client to use Colab, and start the bridge:

   ```bash
   gpu-bridge client add my-app --backend colab --workload gpt-sovits
   gpu-bridge serve
   ```

4. `gpu-bridge health` must show `gpt-sovits` on `colab` as ready.

In the application, set the base URL and token, and send `"backend": "colab"`. Every job starts a new runtime and
installs several GB, so expect minutes per line, and set the client's polling deadline above the
`GPU_BRIDGE_MAX_JOB_MINUTES` of 60.

### Application on a remote server

A server without a GPU or a browser can reach the bridge on your PC through an SSH reverse tunnel, opened from the PC
while you test:

```bash
ssh -N -R 127.0.0.1:8750:127.0.0.1:8750 user@server
```

The server then uses `http://127.0.0.1:8750`. SSH encrypts the traffic, and no port is opened to the internet. An
application inside a container does not see the host's `127.0.0.1`; use host networking for the test, or run the
application on the PC. Running it on the PC is the simplest test and needs no tunnel: generate the files there and
deploy them as ordinary media.
