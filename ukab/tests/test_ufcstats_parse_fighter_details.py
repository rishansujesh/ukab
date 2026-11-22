from __future__ import annotations

from ukab.app.services.ufcstats_parse_fighter_details import parse_fighter_details


def test_parse_fighter_details_profile_fields() -> None:
    html = """
    <html>
      <body>
        <ul>
          <li class="b-list__box-list-item">Height: 5' 7"</li>
          <li class="b-list__box-list-item">Weight: 145 lbs.</li>
          <li class="b-list__box-list-item">Reach: 71"</li>
          <li class="b-list__box-list-item">STANCE: Orthodox</li>
          <li class="b-list__box-list-item">DOB: Jul 31, 1989</li>
          <li class="b-list__box-list-item">SLpM: 4.26</li>
          <li class="b-list__box-list-item">Str. Acc.: 52%</li>
          <li class="b-list__box-list-item">SApM: 2.15</li>
          <li class="b-list__box-list-item">Str. Def: 59%</li>
          <li class="b-list__box-list-item">TD Avg.: 2.54</li>
          <li class="b-list__box-list-item">TD Acc.: 32%</li>
          <li class="b-list__box-list-item">TD Def.: 44%</li>
          <li class="b-list__box-list-item">Sub. Avg.: 0.6</li>
        </ul>
      </body>
    </html>
    """
    parsed = parse_fighter_details(
        html, source_url="http://ufcstats.com/fighter-details/cb696ebfb6598724"
    )
    assert parsed["ufcstats_id"] == "cb696ebfb6598724"
    assert parsed["height_cm"] == 170
    assert parsed["weight_lb"] == 145
    assert parsed["reach_cm"] == 180
    assert parsed["stance"] == "Orthodox"
    assert str(parsed["dob"]) == "1989-07-31"
    assert parsed["slpm"] == 4.26
    assert parsed["str_acc_pct"] == 52.0
    assert parsed["sapm"] == 2.15
    assert parsed["str_def_pct"] == 59.0
    assert parsed["td_avg"] == 2.54
    assert parsed["td_acc_pct"] == 32.0
    assert parsed["td_def_pct"] == 44.0
    assert parsed["sub_avg"] == 0.6
