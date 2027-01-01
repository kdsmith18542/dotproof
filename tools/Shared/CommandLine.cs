namespace DotProof.Tools;

/// <summary>
/// The arguments one command accepts. Anything else is an error: a verifier that skipped an option it doesn't know
/// (a typo, or one that belongs to another command) would report a pass for a check it never made.
/// </summary>
/// <param name="Values">Options followed by a value.</param>
/// <param name="Flags">Options that stand alone.</param>
/// <param name="Files">Whether the command also takes file arguments.</param>
internal sealed record CommandSpec(string[] Values, string[] Flags, bool Files = false);

/// <summary>Command-line arguments, read once against a <see cref="CommandSpec"/>.</summary>
internal sealed class CommandLine
{
    private readonly Dictionary<string, string> _values = [];
    private readonly HashSet<string> _flags = [];
    private readonly List<string> _files = [];

    /// <summary>The arguments that are neither an option nor an option's value.</summary>
    public IReadOnlyList<string> Files => _files;

    /// <summary>
    /// Reads <paramref name="args"/>. Throws <see cref="ArgumentException"/> for an option the command doesn't
    /// accept, an option given twice, an option without its value, and a file argument where none is taken.
    /// </summary>
    /// <param name="command">The command's name for error messages, or "" for a run without a command.</param>
    public static CommandLine Parse(string command, IEnumerable<string> args, CommandSpec spec)
    {
        string where = command.Length == 0 ? "" : $" for {command}";
        var line = new CommandLine();
        string[] a = [.. args];
        for (int i = 0; i < a.Length; i++)
        {
            string arg = a[i];
            if (spec.Flags.Contains(arg))
            {
                if (!line._flags.Add(arg)) throw new ArgumentException($"{arg} is given twice.");
            }
            else if (spec.Values.Contains(arg))
            {
                // Only the value of free text may look like an option or be empty.
                if (i + 1 >= a.Length || (!IsFreeText(arg) && (a[i + 1].StartsWith("--", StringComparison.Ordinal) || string.IsNullOrWhiteSpace(a[i + 1]))))
                    throw new ArgumentException($"{arg} needs a value.");
                if (!line._values.TryAdd(arg, a[++i])) throw new ArgumentException($"{arg} is given twice.");
            }
            else if (arg.StartsWith("--", StringComparison.Ordinal))
            {
                throw new ArgumentException($"Unknown option {arg}{where}. Options: {string.Join(", ", spec.Values.Concat(spec.Flags))}.");
            }
            else if (spec.Files) line._files.Add(arg);
            else throw new ArgumentException($"Unexpected argument \"{arg}\"{where}.");
        }
        return line;
    }

    /// <summary>Whether the option's value is text for a model, which can be anything.</summary>
    public static bool IsFreeText(string option) => option is "--prompt" or "--text";

    /// <summary>The option's value, or null if it wasn't given.</summary>
    public string? Value(string name) => _values.GetValueOrDefault(name);

    /// <summary>Whether the flag was given.</summary>
    public bool Has(string flag) => _flags.Contains(flag);

    /// <summary>The value of --activations, 8 or 16, or <paramref name="otherwise"/> if it wasn't given.</summary>
    public int ActivationBits(int otherwise) => Value("--activations") switch
    {
        null => otherwise,
        "8" => 8,
        "16" => 16,
        string other => throw new ArgumentException($"--activations is 8 or 16, not {other}."),
    };

    /// <summary>The option's comma-separated items; empty if it wasn't given, an error if it was given without any.</summary>
    public string[] List(string name)
    {
        if (Value(name) is not string value) return [];
        string[] items = value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return items.Length > 0 ? items : throw new ArgumentException($"{name} needs a value.");
    }
}
