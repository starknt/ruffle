package {
    import flash.display.Sprite;

    public class Test extends Sprite {
        public function Test() {
            var expected:Date = new Date(2025, 11, 4, 2, 0, 0);
            trace("constructor:", new Date("2025/12/04 02:00").time == expected.time);
            trace("parse:", Date.parse("2025/12/04 02:00") == expected.time);
            trace("minutes:", Date.parse("2006/04/12 15:37 UTC") == Date.UTC(2006, 3, 12, 15, 37));
            trace("midnight:", Date.parse("00:00 2006/04/12 GMT-0700") == Date.UTC(2006, 3, 12, 7));
            trace("seconds:", Date.parse("2006/04/12 15:37:09 UTC") == Date.UTC(2006, 3, 12, 15, 37, 9));
            trace("bad minutes:", isNaN(Date.parse("2025/12/04 02:xx")));
            trace("extra field:", isNaN(Date.parse("2025/12/04 02:00:00:00")));
            trace("two times:", isNaN(Date.parse("2025/12/04 02:00 03:00")));
        }
    }
}
