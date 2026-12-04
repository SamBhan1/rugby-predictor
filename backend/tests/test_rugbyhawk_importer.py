from scrape_rugbyhawk import parse_rankings, parse_team_matches


def test_parse_rankings_preserves_public_rating_fields():
    html = """
    <table><tr><th>Rank</th><th>Move</th><th>Team</th><th>W-L-T</th><th>Elo</th><th>PWR</th></tr>
    <tr><td>1</td><td></td><td><a href='/teams/brown.html'>Brown</a></td><td>7-0-0</td><td>2190</td><td>178</td></tr>
    </table>
    """
    rows = parse_rankings(html)
    assert rows == [{
        "rank": "1", "movement_7d": "", "team": "Brown",
        "team_url": "https://rugbyhawk.com/teams/brown.html",
        "wins": "7", "losses": "0", "draws": "0", "elo": "2190", "pwr": "178",
    }]


def test_parse_team_matches_reconstructs_pre_match_elo_and_neutral():
    html = """
    <table><tr><td>Oct 17, 2026</td><td>1435</td><td>-3</td>
    <td><a href='/teams/syracuse.html'>Syracuse</a></td><td>0</td><td>-</td><td>134</td>
    <td><a href='/teams/brown.html'>Brown</a></td><td>+3</td><td>2177</td><td>Yes</td></tr></table>
    """
    rows = parse_team_matches(html, "https://rugbyhawk.com/teams/brown.html", "Brown")
    assert rows[0]["home_team"] == "Syracuse"
    assert rows[0]["away_team"] == "Brown"
    assert rows[0]["neutral"] == "yes"
    assert rows[0]["home_elo_pre"] == "1438.0"
    assert rows[0]["away_elo_pre"] == "2174.0"
