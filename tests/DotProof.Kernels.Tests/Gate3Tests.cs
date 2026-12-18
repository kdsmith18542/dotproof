using System.Security.Cryptography;
using System.Text.Json;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Gate 3: receipts and a verifier. Receipts for the synthetic model must be identical on every path and verify by
/// replay; tampered receipts must fail; the signature scheme is pinned by known answers computed with independent
/// implementations (dilithium-py for ML-DSA-65, pyca/cryptography for Ed25519).
/// </summary>
public class Gate3Tests
{
    private static readonly ReceiptSigningKey FixedKey = new([.. Enumerable.Range(0, 32).Select(i => (byte)i)], [.. Enumerable.Range(32, 32).Select(i => (byte)i)]);

    private static string Fixture(string name) => File.ReadAllText(Path.Combine(AppContext.BaseDirectory, name));

    [Fact]
    public void Fixed_seeds_give_the_known_public_keys()
    {
        // From FIPS 204 ML-DSA.KeyGen_internal and RFC 8032 key generation in two other libraries; see the class summary.
        Assert.Equal("d666806e11cee19a7c989f7445f90dd419cf4d2d51db8c0fdb4c0f0a542238c9", Convert.ToHexStringLower(SHA256.HashData(FixedKey.PublicKey.MlDsa65)));
        Assert.Equal("29acbae141bccaf0b22e1a94d34d0bc7361e526d0bfe12c89794bc9322966dd7", Convert.ToHexStringLower(FixedKey.PublicKey.Ed25519));
        Assert.Equal("23362f71f5bda28dddbfee6897aea86b6445c9cec53a715d139fe4977cb470c3", FixedKey.PublicKey.KeyIdHex);
    }

    [Fact]
    public void The_fixture_receipt_verifies_by_full_replay()
    {
        // Signed once with the fixed key; its hashes and both signatures were also checked with the libraries above.
        SealedReceipt r = ReceiptFile.Read(Fixture("gate3-fixture.receipt.json"));
        ReceiptPublicKey trusted = ReceiptFile.ReadPublicKey(Fixture("gate3-fixture.public-key.json"));
        Assert.True(trusted.SameKey(FixedKey.PublicKey));
        Assert.Equal("3dc9262bfaf7e81810a8d29cb707af35be764fa7f3be4122998c46f277dfbf7a", Convert.ToHexStringLower(r.Chain.HeadHash()));
        foreach (IsaPath p in Int8MatMul.SupportedPaths())
        {
            VerifyResult v = Verifier.Verify(r, new VerifyOptions([trusted], Gate3Check.Synthetic, ReplayMode.Full, Path: p));
            Assert.True(v.Passed, $"{p}: {v.FirstFailure}");
        }
        // The same run recorded now gives the same chain.
        ReceiptChain again = Recorder.Record(Gate3Check.Synthetic, [1, 5, 77, 300], 8, 16 * FixedPoint.One, 42, stopAtBos: true);
        Assert.Equal(r.Chain.HeadHash(), again.HeadHash());
    }

    [Fact]
    public void Honest_synthetic_receipts_are_identical_on_every_path_and_verify()
    {
        var key = ReceiptSigningKey.Generate();
        var results = Gate3Check.Honest("greedy", Gate3Check.SyntheticGreedy, Gate3Check.Synthetic, Gate3Check.SyntheticGreedyHead, key)
            .Concat(Gate3Check.Honest("sampled", Gate3Check.SyntheticSampled, Gate3Check.Synthetic, Gate3Check.SyntheticSampledHead, key)).ToList();
        Assert.All(results, r => Assert.True(r.Passed, $"{r.Name}: {r.Detail}"));
        Assert.Contains(results, r => r.Name.EndsWith("head hash", StringComparison.Ordinal));
    }

    [Fact]
    public void Every_tampered_receipt_is_rejected()
    {
        var results = Gate3Check.Tampered("sampled", Gate3Check.SyntheticSampled(IsaPath.Scalar), Gate3Check.Synthetic, ReceiptSigningKey.Generate()).ToList();
        Assert.True(results.Count >= 20);
        Assert.All(results, r => Assert.True(r.Passed, $"{r.Name}: {r.Detail}"));
    }

    [Fact]
    public void Both_signatures_are_required_and_ml_dsa_is_hedged()
    {
        ReceiptChain chain = Gate3Check.SyntheticGreedy(IsaPath.Scalar);
        SealedReceipt a = FixedKey.Seal(chain), b = FixedKey.Seal(chain);
        Assert.Equal(ReceiptSeal.MlDsa65SignatureSize, a.Seal.MlDsa65Signature.Length);
        Assert.Equal(ReceiptSeal.Ed25519SignatureSize, a.Seal.Ed25519Signature.Length);
        Assert.NotEqual(a.Seal.MlDsa65Signature, b.Seal.MlDsa65Signature); // fresh randomness each time
        Assert.Equal(a.Seal.Ed25519Signature, b.Seal.Ed25519Signature); // Ed25519 is deterministic
        byte[] head = chain.HeadHash();
        Assert.True(a.Seal.MlDsa65Valid(head) && b.Seal.MlDsa65Valid(head) && a.Seal.Ed25519Valid(head));

        var trusted = new VerifyOptions([FixedKey.PublicKey], Replay: ReplayMode.None);
        Assert.True(Verifier.Verify(a, trusted).Passed);
        // Valid ML-DSA with a broken Ed25519 signature, and the other way round, both fail.
        Assert.False(Verifier.Verify(a with { Seal = a.Seal with { Ed25519Signature = new byte[64] } }, trusted).Passed);
        Assert.False(Verifier.Verify(a with { Seal = a.Seal with { MlDsa65Signature = new byte[ReceiptSeal.MlDsa65SignatureSize] } }, trusted).Passed);
        // No trusted keys means nothing verifies.
        Assert.False(Verifier.Verify(a, trusted with { Trusted = [] }).Passed);
    }

    [Fact]
    public void Key_files_round_trip_and_reject_a_wrong_key_id()
    {
        string secret = ReceiptFile.WriteSigningKey(FixedKey);
        Assert.True(ReceiptFile.ReadSigningKey(secret).PublicKey.SameKey(FixedKey.PublicKey));
        string pub = ReceiptFile.WritePublicKey(FixedKey.PublicKey);
        Assert.True(ReceiptFile.ReadPublicKey(pub).SameKey(FixedKey.PublicKey));
        string otherId = ReceiptSigningKey.Generate().PublicKey.KeyIdHex;
        Assert.Throws<InvalidDataException>(() => ReceiptFile.ReadPublicKey(pub.Replace(FixedKey.PublicKey.KeyIdHex, otherId)));
        Assert.Throws<InvalidDataException>(() => ReceiptFile.ReadSigningKey(secret.Replace(FixedKey.PublicKey.KeyIdHex, otherId)));
    }

    [Fact]
    public void Every_record_hash_depends_on_the_one_before()
    {
        ReceiptChain chain = Gate3Check.SyntheticGreedy(IsaPath.Scalar);
        IReadOnlyList<byte[]> hashes = chain.RecordHashes();
        Assert.Equal(chain.Steps.Count + 2, hashes.Count);
        Assert.Equal(hashes.Count, hashes.Select(Convert.ToHexStringLower).Distinct().Count());
        // Changing only the header changes the head.
        var changed = chain with { Header = chain.Header with { MaxNewTokens = chain.Header.MaxNewTokens + 1 } };
        Assert.NotEqual(chain.HeadHash(), changed.HeadHash());
    }

    [Fact]
    public void Spot_checks_need_valid_step_numbers()
    {
        SealedReceipt r = FixedKey.Seal(Gate3Check.SyntheticGreedy(IsaPath.Scalar));
        var o = new VerifyOptions([FixedKey.PublicKey], Gate3Check.Synthetic, ReplayMode.Steps, [r.Chain.Steps.Count]);
        Assert.False(Verifier.Verify(r, o).Passed);
        Assert.False(Verifier.Verify(r, o with { Model = null, Steps = [0] }).Passed); // replay without a model
        Assert.True(Verifier.Verify(r, o with { Steps = [0, r.Chain.Steps.Count - 1] }).Passed);
    }

    // The real model, when present.
    [Fact]
    public void Stories260K_receipts_match_golden_file_and_gate2_tokens()
    {
        string? dir = Environment.GetEnvironmentVariable("DOTPROOF_MODEL_DIR");
        bool required = Environment.GetEnvironmentVariable("DOTPROOF_REQUIRE_MODEL") == "1";
        if (dir is null || !File.Exists(Path.Combine(dir, Gate2.ModelFile)))
        {
            Assert.False(required, "DOTPROOF_REQUIRE_MODEL is set but the model is not in DOTPROOF_MODEL_DIR.");
            Assert.Skip("Set DOTPROOF_MODEL_DIR to a folder with stories260K.bin and tok512.bin (the Gate 2 runner's --fetch downloads them).");
        }
        Gate2.Loaded loaded = Gate2.Load(dir);
        var model = new ReceiptModel(loaded.Model, Convert.FromHexString(Gate2.ModelSha256), Convert.FromHexString(Gate2.TokenizerSha256));
        using JsonDocument golden = JsonDocument.Parse(Fixture("gate3-golden.json"));
        using JsonDocument gate2 = JsonDocument.Parse(Fixture("gate2-golden.json"));
        Assert.Equal(ReceiptFormat.Format, golden.RootElement.GetProperty("format").GetString());
        foreach (Gate2Case c in Gate2.Cases)
        {
            JsonElement g = golden.RootElement.GetProperty("cases").GetProperty(c.Name);
            ReceiptChain chain = Recorder.Record(model, loaded.Tokenizer.Encode(c.Prompt), c.MaxNewTokens, c.TemperatureQ16, c.Seed, c.StopAtBos,
                Int8MatMul.SupportedPaths().Last());
            Assert.Equal(g.GetProperty("head_sha256").GetString(), Convert.ToHexStringLower(chain.HeadHash()));
            Assert.Equal(g.GetProperty("steps").GetInt32(), chain.Steps.Count);
            // The receipt's tokens are the ones Gate 2 pins.
            Assert.Equal(gate2.RootElement.GetProperty("cases").GetProperty(c.Name).GetProperty("tokens").GetString(), string.Join(' ', chain.AllTokens()));
        }
    }
}
