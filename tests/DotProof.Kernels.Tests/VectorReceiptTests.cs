using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>Receipts for vectors: what a valid one covers, every way that one or what it is checked against can be wrong, and its hash.</summary>
public class VectorReceiptTests
{
    private const int MaxTokens = 9;

    private static readonly ReceiptSigningKey Key = ReceiptSigningKey.Generate(), Other = ReceiptSigningKey.Generate();

    // Nothing here encodes a text, so the tokenizer can be any bytes.
    private static readonly ReceiptModel Model = new(SyntheticQwen3.Model, SHA256.HashData(SyntheticQwen3.ModelFile()), SHA256.HashData("a tokenizer"u8));

    private static readonly VectorText[] Texts =
    [
        new("a1", "how do I check a signature", [5, 42, 79, 116, 153, 190, 227, 0]),
        new("\u00e9 \"2\"\n", "caf\u00e9 \ud83d\ude00", [7, 0]),
        new("", "", [0]),
        new("d", "a text that was cut", [300, 301, 302, 303, 304, 305, 306, 307, 0]),
    ];

    private static readonly int[][] Made = Embed(Model);
    private static readonly SealedVectorReceipt Good = Key.Seal(VectorReceipt.Of(Model, MaxTokens, Texts, Made));

    private static int[][] Embed(ReceiptModel model)
    {
        var vectors = new int[Texts.Length][];
        Embedder.EmbedAll(model.Model, [.. Texts.Select(t => t.Tokens!)], (i, v) => vectors[i] = v);
        return vectors;
    }

    private static TextVector[] Vectors() => [.. Texts.Select((t, i) => new TextVector(t.Id, t.Tokens!.Length, [.. Made[i]]))];

    private static VectorVerifyOptions Full => new([Other.PublicKey, Key.PublicKey], Vectors(), Texts, Model);
    private static VectorVerifyOptions None => new([Key.PublicKey], Vectors(), Replay: ReplayMode.None);

    private static void Fails(string check, string detail, SealedVectorReceipt receipt, VectorVerifyOptions options)
    {
        VerifyResult v = VectorVerifier.Verify(receipt, options);
        Assert.False(v.Passed);
        Assert.Equal(check, v.FirstFailure!.Name);
        Assert.Contains(detail, v.FirstFailure.Detail);
        if (check != "replay") Assert.DoesNotContain(v.Checks, c => c.Name == "replay"); // the model doesn't run after a failure
    }

    private static T[] With<T>(T[] items, int at, Func<T, T> change) => [.. items.Select((x, i) => i == at ? change(x) : x)];

    private static VectorReceipt Changed(int at, Func<VectorEntry, VectorEntry> change) => Good.Receipt with { Texts = With([.. Good.Receipt.Texts], at, change) };

    [Fact]
    public void A_receipt_survives_its_file_and_every_mode_passes()
    {
        string json = VectorReceiptFile.Write(Good);
        SealedVectorReceipt read = VectorReceiptFile.Read(json);
        Assert.Equal(json, VectorReceiptFile.Write(read));
        Assert.Equal(VectorReceiptFormat.Hash(Good.Receipt), VectorReceiptFormat.Hash(read.Receipt));
        Assert.Equal(Texts.Select(t => t.Id), read.Receipt.Texts.Select(t => t.Id));

        foreach (IsaPath path in Int8MatMul.SupportedPaths())
        {
            VerifyResult full = VectorVerifier.Verify(read, Full with { Path = path, MaxThreads = 3 });
            Assert.True(full.Passed, full.FirstFailure?.Detail);
            Assert.Contains("4 of 4 vectors recomputed", full.Checks.Single(c => c.Name == "replay").Detail);
        }
        VerifyResult spot = VectorVerifier.Verify(read, Full with { Replay = ReplayMode.Steps, Chosen = [3, 1, 3], Texts = With(With(Texts, 0, t => t with { Tokens = null }), 2, t => t with { Tokens = null }) });
        Assert.True(spot.Passed, spot.FirstFailure?.Detail);
        Assert.Contains("2 of 4 vectors recomputed", spot.Checks.Single(c => c.Name == "replay").Detail);
        VerifyResult none = VectorVerifier.Verify(read, None);
        Assert.True(none.Passed);
        Assert.Equal(["trusted key", "ML-DSA-65 signature", "Ed25519 signature", "vectors"], none.Checks.Select(c => c.Name));
    }

    // The hash was computed by a Python script from the receipt's JSON and docs/formats.md alone, and every machine must get it.
    [Fact]
    public void The_hash_of_a_known_receipt_never_changes()
    {
        Assert.Equal("ec61d7ad24f26debeea37e71f31c6b76f9f1d075a9008848247b57d67d689eea", VectorReceiptFormat.HashHex(Good.Receipt));
    }

    [Fact]
    public void Only_a_trusted_key_with_two_valid_signatures_counts()
    {
        Fails("trusted key", "is not one of the 1 trusted key(s)", Good, None with { Trusted = [Other.PublicKey] });
        Fails("trusted key", "", Good, None with { Trusted = [] });
        byte[] Flip(byte[] b) => With(b, 9, x => (byte)(x ^ 1));
        Fails("ML-DSA-65 signature", "INVALID", Good with { Seal = Good.Seal with { MlDsa65Signature = Flip(Good.Seal.MlDsa65Signature) } }, Full);
        Fails("Ed25519 signature", "INVALID", Good with { Seal = Good.Seal with { Ed25519Signature = Flip(Good.Seal.Ed25519Signature) } }, Full);
        Fails("ML-DSA-65 signature", "INVALID", Good with { Seal = Good.Seal with { MlDsa65Signature = [] } }, Full);
        // Another key's signatures under the trusted key's name.
        ReceiptSeal stranger = Other.Seal(Good.Receipt).Seal;
        Fails("ML-DSA-65 signature", "INVALID", Good with { Seal = stranger with { PublicKey = Key.PublicKey } }, Full);
    }

    [Fact]
    public void A_seal_of_another_kind_does_not_count()
    {
        byte[] hash = VectorReceiptFormat.Hash(Good.Receipt);
        foreach (SealDomain domain in new[] { SealDomain.Receipt, SealDomain.Manifest, SealDomain.Rotation, SealDomain.Revocation, SealDomain.Link, SealDomain.ContractRun, SealDomain.Release })
        {
            SealedVectorReceipt other = Good with { Seal = Key.Sign(domain, hash) };
            Fails("ML-DSA-65 signature", "INVALID", other, Full);
            Assert.False(VectorVerifier.Verify(other, Full).Checks.Single(c => c.Name == "Ed25519 signature").Passed);
            Assert.False(Good.Seal.MlDsa65Valid(domain, hash));
            Assert.False(Good.Seal.Ed25519Valid(domain, hash));
        }
    }

    [Fact]
    public void Nothing_in_a_sealed_receipt_can_change()
    {
        VectorReceipt r = Good.Receipt;
        byte[] zero = new byte[32];
        VectorReceipt[] changed =
        [
            r with { Arithmetic = ModelSettings.Int2, Settings = r.Settings with { ActivationBits = 8 } },
            r with { ModelSha256 = zero }, r with { TokenizerSha256 = zero }, r with { QuantizedSha256 = zero },
            r with { Settings = r.Settings with { RopeBase = 999 } }, r with { Settings = r.Settings with { NormEpsilonQ32 = 1 } },
            r with { Settings = r.Settings with { RopeLayout = RopeLayout.Interleaved } }, r with { Settings = r.Settings with { QkNorm = false } },
            r with { MaxTokens = 0 }, r with { MaxTokens = 10 }, r with { Dimensions = 63 },
            r with { Texts = [.. r.Texts.Take(3)] }, r with { Texts = [.. r.Texts, r.Texts[0] with { Id = "more" }] }, r with { Texts = [.. r.Texts.Reverse()] },
            Changed(0, e => e with { Id = "A1" }), Changed(0, e => e with { TextSha256 = zero }), Changed(0, e => e with { Tokens = 7 }),
            Changed(3, e => e with { TokensSha256 = zero }), Changed(3, e => e with { VectorSha256 = zero }),
        ];
        Assert.Equal(changed.Length + 1, changed.Append(r).Select(VectorReceiptFormat.HashHex).Distinct().Count());
        foreach (VectorReceipt c in changed) Fails("ML-DSA-65 signature", "INVALID", Good with { Receipt = c }, Full);
    }

    [Fact]
    public void Vectors_that_are_not_the_receipts_fail_in_every_mode()
    {
        TextVector[] v = Vectors();
        (string Detail, TextVector[] Vectors)[] cases =
        [
            ("vector 4 differs", With(v, 3, x => x with { Vector = With(x.Vector, 63, n => n + 1) })),
            ("vector 1 has another id", With(v, 0, x => x with { Id = "a2" })),
            ("vector 2 says it is from 3 tokens; the receipt says 2", With(v, 1, x => x with { Tokens = 3 })),
            ("vector 1 has 63 numbers; the receipt says 64", With(v, 0, x => x with { Vector = x.Vector[..63] })),
            ("vector 1 has 65 numbers", With(v, 0, x => x with { Vector = [.. x.Vector, 0] })),
            ("there are 3 vectors; the receipt has 4", v[..3]),
            ("there are 0 vectors", []),
            ("there are more vectors than the 4", [.. v, v[0]]),
            ("vector 1 has another id", [.. v.Reverse()]),
            // Right ids in the right order, but two vectors changed places.
            ("vector 1 differs", With(With(v, 0, x => x with { Vector = v[1].Vector }), 1, x => x with { Vector = v[0].Vector })),
        ];
        foreach ((string detail, TextVector[] vectors) in cases)
        {
            Fails("vectors", detail, Good, None with { Vectors = vectors });
            Fails("vectors", detail, Good, Full with { Vectors = vectors });
        }
    }

    [Fact]
    public void Texts_that_are_not_the_receipts_fail_in_every_mode()
    {
        (string Detail, VectorText[] Texts)[] cases =
        [
            ("text 1 differs", With(Texts, 0, t => t with { Text = t.Text + " " })),
            ("text 4 differs", With(Texts, 3, t => t with { Text = t.Text + ", somewhere the model doesn't see" })),
            ("text 2 has another id", With(Texts, 1, t => t with { Id = "e" })),
            ("text 1 isn't valid Unicode", With(Texts, 0, t => t with { Text = "\ud800" })),
            ("there are 3 texts; the receipt has 4", Texts[..3]),
            ("text 1 has another id", [.. Texts.Reverse()]),
        ];
        foreach ((string detail, VectorText[] texts) in cases)
        {
            Fails("texts", detail, Good, None with { Texts = texts });
            Fails("texts", detail, Good, Full with { Texts = texts });
        }
        Assert.True(VectorVerifier.Verify(Good, None with { Texts = [.. Texts.Select(t => t with { Tokens = null })] }).Passed);
    }

    [Fact]
    public void A_replay_needs_the_receipts_model_and_tokens()
    {
        Fails("model files", "none was given", Good, Full with { Model = null });
        Fails("texts", "none were given", Good, Full with { Texts = null });
        Fails("model files", "differs from the receipt's", Good, Full with { Model = new(Model.Model, new byte[32], Model.TokenizerSha256) });
        Fails("model files", "differs from the receipt's", Good, Full with { Model = new(Model.Model, Model.ModelSha256, new byte[32]) });
        Fails("model settings", "8-bit activations", Good, Full with { Model = Model.WithActivationBits(8) });
        // Files that claim to be the receipt's, with other weights.
        QuantizedModel weights = SyntheticSettingsCheck.Model;
        var settings = Good.Receipt with { Settings = weights.Config.Settings, Arithmetic = weights.Config.Settings.Arithmetic };
        Fails("integer model", "different integer weights", Key.Seal(settings), Full with { Model = new(weights, Model.ModelSha256, Model.TokenizerSha256) });

        Fails("tokens", "text 3 was given without its tokens", Good, Full with { Texts = With(Texts, 2, t => t with { Tokens = null }) });
        Fails("tokens", "text 1 gives other tokens", Good, Full with { Texts = With(Texts, 0, t => t with { Tokens = [5, 42] }) });
        Fails("tokens", "text 1 gives other tokens", Good, Full with { Texts = With(Texts, 0, t => t with { Tokens = With(t.Tokens!, 0, x => x + 1) }) });
        VectorVerifyOptions steps = Full with { Replay = ReplayMode.Steps };
        Fails("chosen texts", "no vectors were chosen", Good, steps);
        Fails("chosen texts", "no vectors were chosen", Good, steps with { Chosen = [] });
        Fails("chosen texts", "counted from 0", Good, steps with { Chosen = [4] });
        Fails("chosen texts", "counted from 0", Good, steps with { Chosen = [0, -1] });
    }

    [Fact]
    public void Only_a_replay_catches_a_signer_who_lies()
    {
        int[][] lies = With(Made, 2, v => With(v, 0, n => n + 1));
        SealedVectorReceipt lie = Key.Seal(VectorReceipt.Of(Model, MaxTokens, Texts, lies));
        TextVector[] vectors = With(Vectors(), 2, v => v with { Vector = lies[2] });
        Assert.True(VectorVerifier.Verify(lie, None with { Vectors = vectors, Texts = Texts }).Passed);
        Fails("replay", "1 of 4 recomputed vector(s) differ from the receipt's; the first is vector 3", lie, Full with { Vectors = vectors });
        Fails("replay", "the first is vector 3", lie, Full with { Vectors = vectors, Replay = ReplayMode.Steps, Chosen = [1, 2] });
        Assert.True(VectorVerifier.Verify(lie, Full with { Vectors = vectors, Replay = ReplayMode.Steps, Chosen = [0, 1, 3] }).Passed); // a spot check can miss it

        // Vectors that were made with fewer activation bits, or from other tokens than the text's.
        int[][] coarse = Embed(Model.WithActivationBits(8));
        Fails("replay", "differ from the receipt's", Key.Seal(VectorReceipt.Of(Model, MaxTokens, Texts, coarse)),
            Full with { Vectors = [.. Vectors().Select((v, i) => v with { Vector = coarse[i] })] });
        VectorText[] swapped = With(Texts, 0, t => t with { Tokens = Texts[3].Tokens });
        int[][] from = With(Made, 0, _ => Made[3]);
        Fails("tokens", "text 1 gives other tokens", Key.Seal(VectorReceipt.Of(Model, MaxTokens, swapped, from)),
            Full with { Vectors = With(Vectors(), 0, _ => new(Texts[0].Id, Texts[3].Tokens!.Length, Made[3])) });
    }

    [Fact]
    public void Tokens_the_model_cannot_take_fail_before_it_runs()
    {
        foreach ((int[] tokens, string detail) in new[] { (new int[81], "the model's context is 80"), (new[] { 512 }, "outside the vocabulary of 512"), (new[] { -1 }, "outside the vocabulary") })
        {
            VectorText[] texts = With(Texts, 1, t => t with { Tokens = tokens });
            Fails("tokens", detail, Key.Seal(VectorReceipt.Of(Model, 0, texts, Made)), Full with { Texts = texts, Vectors = null });
        }
        VectorReceipt wide = VectorReceipt.Of(Model, MaxTokens, Texts, Made) with { Dimensions = 128 };
        Fails("vector size", "the receipt says 128 numbers; this model gives 64", Key.Seal(wide), Full with { Vectors = null });
    }

    [Fact]
    public void A_receipt_that_breaks_a_rule_is_neither_sealed_nor_read_nor_verified()
    {
        VectorReceipt r = Good.Receipt;
        (string Problem, VectorReceipt Receipt)[] cases =
        [
            ("The arithmetic is none of", r with { Arithmetic = "dotproof-int/4" }),
            ("belong to dotproof-int/3", r with { Arithmetic = ModelSettings.Int2 }),
            ("Model settings", r with { Settings = r.Settings with { RopeBase = 1 } }),
            ("The token limit is negative", r with { MaxTokens = -1 }),
            ("The vectors have no numbers", r with { Dimensions = 0 }),
            ("The receipt has no texts", r with { Texts = [] }),
            ("Text 2 has the id of an earlier one", Changed(1, e => e with { Id = "a1" })),
            ("Text 1 has no tokens", Changed(0, e => e with { Tokens = 0 })),
            ("Text 4 has 10 tokens, more than the limit of 9", Changed(3, e => e with { Tokens = 10 })),
        ];
        foreach ((string problem, VectorReceipt receipt) in cases)
        {
            Assert.Contains(problem, Assert.Throws<ArgumentException>(() => Key.Seal(receipt)).Message);
            Fails("receipt", problem, Good with { Receipt = receipt }, Full);
        }
        Assert.ThrowsAny<ArgumentException>(() => Key.Seal(Changed(0, e => e with { Id = "\udc00" })));
        Fails("receipt", "", Good with { Receipt = Changed(0, e => e with { VectorSha256 = new byte[31] }) }, Full);

        void Refused(string message, Action<JsonNode> change)
        {
            JsonNode root = JsonNode.Parse(VectorReceiptFile.Write(Good))!;
            change(root);
            Assert.Contains(message, Assert.Throws<InvalidDataException>(() => VectorReceiptFile.Read(root.ToJsonString())).Message);
        }
        Refused("has the id of an earlier one", n => n["texts"]![1]!["id"] = "a1");
        Refused("The receipt has no texts.", n => n["texts"] = new JsonArray());
        Refused("more than the limit", n => n["max_tokens"] = 3);
        Refused("receipt_sha256 differs", n => n["texts"]![0]!["id"] = "a2");
        Refused("receipt_sha256 differs", n => n["max_tokens"] = 0);
        Refused("Unknown format dotproof-vector-receipt/2", n => n["format"] = "dotproof-vector-receipt/2");
        Refused("key_id differs", n => n["seal"]!["key_id"] = Other.PublicKey.KeyIdHex);
    }

    [Fact]
    public void Receipts_of_the_two_kinds_are_not_read_as_each_other()
    {
        Assert.Throws<InvalidDataException>(() => ReceiptFile.Read(VectorReceiptFile.Write(Good)));
        Assert.Throws<InvalidDataException>(() => VectorReceiptFile.Read(ReceiptFile.Write(Key.Seal(Gate3Check.SyntheticGreedy(IsaPath.Scalar)))));
    }

    [Fact]
    public void Making_a_receipt_needs_a_vector_and_tokens_for_every_text()
    {
        Assert.Throws<ArgumentException>(() => VectorReceipt.Of(Model, 0, Texts, Made[..3]));
        Assert.Throws<ArgumentException>(() => VectorReceipt.Of(Model, 0, Texts, With(Made, 0, v => v[..63])));
        Assert.Throws<ArgumentException>(() => VectorReceipt.Of(Model, 0, With(Texts, 0, t => t with { Tokens = null }), Made));
        Assert.ThrowsAny<ArgumentException>(() => VectorReceipt.Of(Model, 0, With(Texts, 0, t => t with { Text = "\ud800" }), Made));
    }

    // The tool refuses too many texts before it runs the model, by counting 400 bytes and the id for each.
    [Fact]
    public void A_text_takes_less_room_in_a_file_than_the_tool_reckons()
    {
        int Size(int n) => Encoding.UTF8.GetByteCount(VectorReceiptFile.Write(Good with
        {
            Receipt = Good.Receipt with { MaxTokens = 0, Texts = [.. Enumerable.Range(0, n).Select(i => Good.Receipt.Texts[0] with { Id = $"{i:d8}", Tokens = int.MaxValue })] },
        }));
        Assert.InRange((Size(101) - Size(1)) / 100 - 8, 300, 400);
        Assert.InRange(Size(1), 0, 16 << 10);
    }
}
