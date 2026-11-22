from __future__ import annotations

from ukab.app.services.ufcstats_parse_fight_result import parse_fight_result_details


def test_parse_fight_result_details_completed_page_fields() -> None:
    html = """
    <html>
      <body>
        <div class="b-fight-details__person">
          <i class="b-fight-details__person-status b-fight-details__person-status_style_green">W</i>
          <h3 class="b-fight-details__person-name">Alpha Fighter</h3>
        </div>
        <div class="b-fight-details__person">
          <i class="b-fight-details__person-status b-fight-details__person-status_style_gray">L</i>
          <h3 class="b-fight-details__person-name">Beta Fighter</h3>
        </div>
        <p class="b-fight-details__text-item">Method: Decision - Majority</p>
        <p class="b-fight-details__text-item">Round: 5</p>
        <p class="b-fight-details__text-item">Time: 5:00</p>
        <p class="b-fight-details__text-item">Time format: 5 Rnd (5-5-5-5-5)</p>
        <p class="b-fight-details__text-item">Referee: Marc Goddard</p>
        <p class="b-fight-details__text-item">Details: Judge Notes</p>
      </body>
    </html>
    """
    parsed = parse_fight_result_details(html)
    assert parsed["winner_name"] == "Alpha Fighter"
    assert parsed["method"] == "M-DEC"
    assert parsed["method_raw"] == "Decision - Majority"
    assert parsed["round_ended"] == 5
    assert parsed["time_ended_seconds"] == 300
    assert parsed["time_format"] == "5 Rnd (5-5-5-5-5)"
    assert parsed["referee"] == "Marc Goddard"
    assert parsed["details"] == "Judge Notes"


def test_parse_fight_result_details_majority_draw_has_no_winner() -> None:
    html = """
    <html>
      <body>
        <div class="b-fight-details__person">
          <i class="b-fight-details__person-status b-fight-details__person-status_style_blue">D</i>
          <h3 class="b-fight-details__person-name">Ricky Simon</h3>
        </div>
        <div class="b-fight-details__person">
          <i class="b-fight-details__person-status b-fight-details__person-status_style_blue">D</i>
          <h3 class="b-fight-details__person-name">Adrian Yanez</h3>
        </div>
        <p class="b-fight-details__text-item">Method: Decision - Majority</p>
        <p class="b-fight-details__text-item">Round: 3</p>
        <p class="b-fight-details__text-item">Time: 5:00</p>
      </body>
    </html>
    """
    parsed = parse_fight_result_details(html)
    assert parsed["winner_name"] is None
    assert parsed["method"] == "M-DEC"
    assert parsed["round_ended"] == 3
    assert parsed["time_ended_seconds"] == 300
