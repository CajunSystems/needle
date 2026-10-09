package dev.needle.ingest;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class HtmlToMarkdownTest {

    private static String md(String html) {
        return HtmlToMarkdown.convert(html).markdown();
    }

    @Test
    void keepsHeadingsAndParagraphs() {
        assertEquals("# Guide\n\nIntro text.\n\n## Install\n\nRun it.",
                md("<h1>Guide</h1><p>Intro <b>text</b>.</p><h2>Install</h2><p>Run it.</p>"));
    }

    @Test
    void readsTheTitle() {
        assertEquals("API keys", HtmlToMarkdown.convert("<html><head><title> API keys </title></head><body>x</body></html>").title());
        assertEquals("", HtmlToMarkdown.convert("<p>x</p>").title());
    }

    @Test
    void dropsScriptsStylesAndPageChrome() {
        String out = md("<nav>Home | Docs</nav><script>var x = 1;</script><style>p{}</style>"
                + "<main><p>Content.</p></main><footer>Copyright</footer>");

        assertEquals("Content.", out);
    }

    @Test
    void preservesPreformattedCodeAsAFencedBlock() {
        String out = md("<p>Run:</p><pre><code class=\"language-bash\">npm install\n\n# done\n</code></pre>");

        assertEquals("Run:\n\n```bash\nnpm install\n\n# done\n```", out);
    }

    @Test
    void rendersListsWithNesting() {
        assertEquals("- one\n- two\n  - two a",
                md("<ul><li>one</li><li>two<ul><li>two a</li></ul></li></ul>"));
    }

    @Test
    void rendersTableRowsAsSeparatedCells() {
        assertEquals("Flag | Meaning\n-k | results",
                md("<table><tr><th>Flag</th><th>Meaning</th></tr><tr><td>-k</td><td>results</td></tr></table>"));
    }

    @Test
    void keepsInlineCodeAndLinkText() {
        assertEquals("Call `rotate()` from the console.",
                md("<p>Call <code>rotate()</code> from the <a href=\"/c\">console</a>.</p>"));
    }

    @Test
    void collapsesWhitespaceButKeepsWordsApart() {
        String out = md("<p>alpha\n   beta</p>\n\n\n<div>gamma<span> delta</span></div>");

        assertEquals("alpha beta\n\ngamma delta", out);
        assertFalse(out.contains("\n\n\n"));
    }

    @Test
    void anEmptyHeadingIsDropped() {
        assertTrue(md("<h2> </h2><p>x</p>").startsWith("x"));
    }
}
