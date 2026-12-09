package {
    import flash.display.MovieClip;

    public class Test extends MovieClip {
        public var probe:Object;
        public function Test() {
            var base:Base = new Base();
            probe = base;
            trace("initial", base.value);
            base.field = 19;
            trace("updated", base.value);
            var alias:Base = base;
            trace("alias", alias.value);
            var child:Base = new Child();
            trace("override", child.value);
            child.field = 23;
            trace("override updated", child.value);
            trace("effects", base.sideEffect, base.sideEffect, base.calls);
            try { trace(base.failure); } catch (e:Error) { trace("caught", e.message); }
            var payload:Payload = new Payload();
            base.untyped = payload;
            trace("coerce", base.text, base.text, payload.calls);
            var bound:Function = base.read;
            trace("bound", bound(), bound());
            try { bound(99); } catch (e:ArgumentError) { trace("argument", e.errorID); }
            trace("after error", base.value);
            var wrapper:Wrapper = new Wrapper();
            wrapper.child = base;
            trace("forward", wrapper.forward, wrapper.forward);
            base.field = 26;
            trace("updated forward", wrapper.forward);
            base.field = 19;
            wrapper.child = child;
            trace("override forward", wrapper.forward);
            wrapper.child = null;
            try { trace(wrapper.forward); } catch (e:TypeError) { trace("null forward", e.errorID); }
            wrapper.fields = {key: 12};
            trace("lookup", wrapper.read("key"), wrapper.read("key"));
            wrapper.fields.key = 44;
            trace("updated lookup", wrapper.read("key"));
            delete wrapper.fields.key;
            trace("absent", wrapper.read("key"));
            wrapper.fields = {key: 58};
            trace("replacement", wrapper.read("key"));
            wrapper.fields = new Exotic();
            trace("dynamic getter", wrapper.read("key"), wrapper.read("key"));
            wrapper.fields = {key: 13};
            var empty:Wrapper = new Wrapper();
            empty.fields = {key: 0};
            var items:Array = [empty,wrapper,empty,wrapper];
            trace("numeric", wrapper.count, wrapper.count, items.filter(wrapper.nonzero).length);
            wrapper.fields.key = 0;
            trace("changed",items.filter(wrapper.nonzero).length);
            wrapper.fields.key = new CounterValue();
            trace("convert",wrapper.count,wrapper.count,wrapper.fields.key.calls);
            var changed:Wrapper = new OtherWrapper();
            trace("override filter",[changed,changed].filter(wrapper.nonzero).length,changed.calls);
            stop();
        }
    }
}

class Base {
    public var field:int = 7;
    public var calls:int = 0;
    public var untyped:*;
    public function get value():int { return field; }
    public function get freshValue():int { return field; }
    public function read():int { return field; }
    public function get sideEffect():int { return ++calls; }
    public function get failure():int { throw new Error("getter error"); }
    public function get text():String { return untyped; }
}

class Child extends Base {
    override public function get value():int { return field + 100; }
}

class Payload {
    public var calls:int = 0;
    public function toString():String { calls++; return "converted"; }
}

class Wrapper {
    public var child:Base;
    public var fields:Object;
    public var calls:int = 0;
    private static const KEY:String = "key";
    public function get count():int { return int(read(KEY)); }
    public function nonzero(item:Wrapper, index:int, array:Array):Boolean {
        if (item.count == 0) return false;
        return true;
    }
    public function get forward():int { return child.value; }
    public function read(key:String):* {
        if (fields.hasOwnProperty(key)) return fields[key];
        return null;
    }
}

class Exotic {
    private var calls:int = 0;
    public function get key():int { return ++calls; }
}

class CounterValue {
    public var calls:int = 0;
    public function valueOf():int { return ++calls; }
}
class OtherWrapper extends Wrapper {
    override public function get count():int { return calls++; }
}
