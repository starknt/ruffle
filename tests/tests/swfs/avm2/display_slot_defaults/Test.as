package {
    import flash.display.Sprite;

    public class Test extends Sprite {
        public var amount:Number = 0;
        public var payload:Object = null;
        public var untyped:*;

        public function Test(child:Boolean = false) {
            if (child) {
                return;
            }

            var first:Test = new Test(true);
            var second:Test = new Test(true);
            trace(1 / first.amount, 1 / second.amount);
            first.amount = -1 / Number.POSITIVE_INFINITY;
            trace(1 / first.amount, 1 / second.amount);

            trace(typeof first.untyped, first.payload === null);
            second.untyped = null;
            trace(first.untyped === undefined, second.untyped === null);

            var target:Object = {};
            first.payload = target;
            trace(first.payload === target, second.payload === null);
            first.payload = null;
            trace(first.payload === null);
        }
    }
}
