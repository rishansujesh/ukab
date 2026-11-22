from __future__ import annotations

from datetime import date

from pytest import MonkeyPatch
from sqlalchemy import create_engine, func, insert, select
from sqlalchemy.engine import Connection
from sqlalchemy.sql.base import Executable

import ukab.app.services.ufcstats_persist_event as persist_event_module
from ukab.app.models import Base
from ukab.app.models.bout import Bout
from ukab.app.models.event import Event
from ukab.app.models.fighter import Fighter


def _exec_insert_id(connection: Connection, statement: Executable) -> int:
    result = connection.execute(statement)
    primary_key = result.inserted_primary_key
    if not primary_key or primary_key[0] is None:
        raise AssertionError("Insert did not return a primary key.")
    if not isinstance(primary_key[0], int):
        raise AssertionError("Insert primary key was not an int.")
    return primary_key[0]


def test_persist_event_details_is_idempotent_and_reconciles_placeholder_bout(
    monkeypatch: MonkeyPatch,
) -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)

    placeholder_event_id: int
    placeholder_fighter_a_id: int
    placeholder_fighter_b_id: int
    with engine.begin() as connection:
        placeholder_event_id = _exec_insert_id(
            connection,
            insert(Event).values(
                ufcstats_id="__placeholder_event__",
                name="Placeholder Event",
                event_date=date(1970, 1, 1),
                location=None,
            ),
        )
        placeholder_fighter_a_id = _exec_insert_id(
            connection,
            insert(Fighter).values(
                full_name="Movsar Evloev",
                ufcstats_id=None,
                height_cm=None,
                reach_cm=None,
                stance=None,
                dob=None,
            ),
        )
        placeholder_fighter_b_id = _exec_insert_id(
            connection,
            insert(Fighter).values(
                full_name="Lerone Murphy",
                ufcstats_id=None,
                height_cm=None,
                reach_cm=None,
                stance=None,
                dob=None,
            ),
        )
        connection.execute(
            insert(Bout).values(
                ufcstats_id="346e3897c2ead99a",
                event_id=placeholder_event_id,
                fighter_a_id=placeholder_fighter_a_id,
                fighter_b_id=placeholder_fighter_b_id,
                weight_class=None,
                scheduled_rounds=None,
                is_title_fight=False,
                winner_fighter_id=None,
                method=None,
                round_ended=None,
                time_ended_seconds=None,
            )
        )

    html = """
    <html>
      <body>
        <h2 class="b-content__title">UFC Fight Night: Sterling vs. Zalal</h2>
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
            <tr data-link="http://ufcstats.com/fight-details/346e3897c2ead99a">
              <td></td>
              <td>
                <a href="http://ufcstats.com/fighter-details/a1">Movsar Evloev</a>
                <a href="http://ufcstats.com/fighter-details/a2">Lerone Murphy</a>
              </td>
              <td></td><td></td><td></td><td></td>
              <td>Featherweight</td>
              <td></td><td></td><td></td>
            </tr>
          </tbody>
        </table>
      </body>
    </html>
    """

    monkeypatch.setattr(persist_event_module, "get_engine", lambda: engine)
    monkeypatch.setattr(
        persist_event_module,
        "get_latest_raw_page",
        lambda source, url: (html, "text/html"),
    )

    result_1 = persist_event_module.persist_event_details(
        event_url="http://ufcstats.com/event-details/e60d773a0a42048a"
    )
    result_2 = persist_event_module.persist_event_details(
        event_url="http://ufcstats.com/event-details/e60d773a0a42048a"
    )

    assert result_1["fights"] == 1
    assert result_2["fights"] == 1

    with engine.connect() as connection:
        event_count = connection.execute(select(func.count()).select_from(Event)).scalar_one()
        fighter_count = connection.execute(select(func.count()).select_from(Fighter)).scalar_one()
        bout_count = connection.execute(select(func.count()).select_from(Bout)).scalar_one()
        assert event_count == 2  # placeholder + actual event
        assert fighter_count == 2
        assert bout_count == 1

        real_event_id = connection.execute(
            select(Event.id).where(Event.ufcstats_id == "e60d773a0a42048a").limit(1)
        ).scalar_one()
        bout_row = connection.execute(
            select(Bout.event_id, Bout.weight_class, Bout.ufcstats_id)
            .where(Bout.ufcstats_id == "346e3897c2ead99a")
            .limit(1)
        ).first()
        assert bout_row is not None
        assert bout_row.event_id == real_event_id
        assert bout_row.weight_class == "Featherweight"
