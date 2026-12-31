namespace DotProof.Tools;

/// <summary>An option of a command.</summary>
/// <param name="Value">What its value is called in the help, or null for an option that stands alone.</param>
internal sealed record Option(string Name, string? Value, string Help);

/// <summary>Options listed together under a heading in the help.</summary>
internal sealed record OptionGroup(string Title, params Option[] Options);

/// <summary>
/// One command. Its options are listed once, here: <see cref="Spec"/> accepts exactly those the help shows.
/// </summary>
/// <param name="Usage">The arguments, as shown after the command's name.</param>
/// <param name="Files">Whether the command takes file arguments besides its options.</param>
internal sealed record Command(string Name, string Summary, string Usage, OptionGroup[] Groups, string[] Examples, Func<Commands, int> Run,
    string? About = null, bool Files = false)
{
    /// <summary>What the command accepts.</summary>
    public CommandSpec Spec { get; } = new(
        [.. Groups.SelectMany(g => g.Options).Where(o => o.Value is not null).Select(o => o.Name)],
        [.. Groups.SelectMany(g => g.Options).Where(o => o.Value is null).Select(o => o.Name)], Files);

    private const int Width = 100, Column = 28;

    /// <summary>Writes the command's help.</summary>
    public void WriteHelp(TextWriter w)
    {
        w.WriteLine(Summary);
        w.WriteLine();
        w.WriteLine($"Usage: dotproof {Name} {Usage}");
        if (About is not null)
        {
            w.WriteLine();
            foreach (string line in Wrap(About, Width)) w.WriteLine(line);
        }
        foreach (OptionGroup group in Groups)
        {
            w.WriteLine();
            w.WriteLine($"{group.Title}:");
            foreach (Option o in group.Options) WriteRow(w, o.Value is null ? o.Name : $"{o.Name} {o.Value}", o.Help);
        }
        w.WriteLine();
        w.WriteLine(Examples.Length == 1 ? "Example:" : "Examples:");
        foreach (string example in Examples) w.WriteLine($"  dotproof {example}");
    }

    /// <summary>Writes a name and its description in two columns.</summary>
    public static void WriteRow(TextWriter w, string name, string help)
    {
        string left = "  " + name;
        foreach (string line in Wrap(help, Width - Column))
        {
            // A long name gets a line of its own.
            if (left.Length > Column - 2) { w.WriteLine(left); left = ""; }
            w.WriteLine(left.PadRight(Column) + line);
            left = "";
        }
    }

    private static IEnumerable<string> Wrap(string text, int width)
    {
        string line = "";
        foreach (string word in text.Split(' '))
        {
            if (line.Length > 0 && line.Length + 1 + word.Length > width) { yield return line; line = ""; }
            line = line.Length == 0 ? word : $"{line} {word}";
        }
        yield return line;
    }
}
