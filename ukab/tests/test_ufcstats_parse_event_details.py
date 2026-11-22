from __future__ import annotations

from ukab.app.services.ufcstats_parse_event_details import parse_event_details


def test_parse_event_details_extracts_metadata_and_fights() -> None:
    html = """
    <html>
      <body>
        <span class="b-content__title-highlight">UFC Fight Night: Alpha vs Beta</span>
        <ul>
          <li class="b-list__box-list-item">Date: April 25, 2026</li>
          <li class="b-list__box-list-item">Location: Las Vegas, Nevada, USA</li>
        </ul>
        <table>
          <thead>
            <tr>
              <th>W/L</th>
              <th>Fighter</th>
              <th>Kd</th>
              <th>Str</th>
              <th>Td</th>
              <th>Sub</th>
              <th>Weight class</th>
              <th>Method</th>
              <th>Round</th>
              <th>Time</th>
            </tr>
          </thead>
          <tbody>
            <tr data-link="http://ufcstats.com/fight-details/abcd1234">
              <td></td>
              <td>
                <a href="http://ufcstats.com/fighter-details/a1">Fighter One</a>
                <a href="http://ufcstats.com/fighter-details/a2">Fighter Two</a>
              </td>
              <td></td><td></td><td></td><td></td>
              <td>Lightweight</td>
              <td></td><td></td><td></td>
            </tr>
            <tr data-link="http://ufcstats.com/fight-details/efgh5678">
              <td></td>
              <td>
                <a href="http://ufcstats.com/fighter-details/b1">Champion A</a>
                <a href="http://ufcstats.com/fighter-details/b2">Contender B</a>
              </td>
              <td></td><td></td><td></td><td></td>
              <td>Bantamweight Title Bout</td>
              <td></td><td></td><td></td>
            </tr>
          </tbody>
        </table>
      </body>
    </html>
    """
    parsed = parse_event_details(html)

    assert parsed["event_name"] == "UFC Fight Night: Alpha vs Beta"
    assert str(parsed["event_date"]) == "2026-04-25"
    assert parsed["location"] == "Las Vegas, Nevada, USA"
    assert len(parsed["fights"]) == 2
    assert parsed["fights"][0]["fight_ufcstats_id"] == "abcd1234"
    assert parsed["fights"][0]["fighter_a_name"] == "Fighter One"
    assert parsed["fights"][0]["fighter_b_name"] == "Fighter Two"
    assert parsed["fights"][0]["weight_class"] == "Lightweight"
    assert parsed["fights"][0]["is_title_fight"] is False
    assert parsed["fights"][1]["is_title_fight"] is True
